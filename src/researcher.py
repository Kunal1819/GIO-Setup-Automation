from __future__ import annotations

import hashlib
import html as html_lib
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from pydantic import BaseModel, Field

from . import config
from .llm import get_chat_model, get_embeddings, invoke_text

REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/126.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "identity",
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class WebSource(BaseModel):
    id: str = ""
    title: str = ""
    url: str
    query: str = ""
    snippet: str = ""
    text: str = ""
    extraction: str = "snippet"
    fetched_at: str = Field(default_factory=_utc_now)


class LocalChunk(BaseModel):
    id: str = ""
    text: str
    source: str = ""
    section: str = ""
    score: float = 0.0
    ingested_at: str = ""


class ResearchBrief(BaseModel):
    topic: str
    thesis_points: list[str] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    local_chunks: list[LocalChunk] = Field(default_factory=list)
    web_sources: list[WebSource] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
    generated_at: str = Field(default_factory=_utc_now)

    def evidence_text(self) -> str:
        parts = [f"TOPIC: {self.topic}", "THESIS BULLETS:"]
        parts.extend(f"- {point}" for point in self.thesis_points)
        if self.local_chunks:
            parts.append("LOCAL EVIDENCE:")
            for chunk in self.local_chunks:
                parts.append(
                    f"[{chunk.id}] {chunk.source} | {chunk.section} | indexed {chunk.ingested_at}\n{chunk.text}"
                )
        if self.web_sources:
            parts.append("WEB EVIDENCE:")
            for source in self.web_sources:
                parts.append(
                    f"[{source.id}] {source.title} | {source.url} | fetched {source.fetched_at} | {source.extraction}\n{source.text}"
                )
        return "\n\n".join(parts)

    def context_for_prompt(self, max_chars: int = 9000) -> str:
        items = len(self.local_chunks) + len(self.web_sources)
        if items == 0:
            return (
                f"TOPIC: {self.topic}\nTHESIS BULLETS:\n"
                + "\n".join(f"- {point}" for point in self.thesis_points)
                + "\n\nNo evidence was retrieved. Do not invent facts."
            )
        per_item = max(180, (max_chars - 1500) // items)
        blocks = [f"TOPIC: {self.topic}", "THESIS BULLETS:"]
        blocks.extend(f"- {point}" for point in self.thesis_points)
        if self.local_chunks:
            blocks.append("LOCAL EVIDENCE:")
            for chunk in self.local_chunks:
                excerpt = chunk.text[: min(per_item, 1000)].strip()
                blocks.append(
                    f"[{chunk.id}] {chunk.source} | {chunk.section} | indexed {chunk.ingested_at}\n{excerpt}"
                )
        if self.web_sources:
            blocks.append("WEB EVIDENCE:")
            for source in self.web_sources:
                excerpt = source.text[: min(per_item, 1400)].strip()
                blocks.append(
                    f"[{source.id}] {source.title} | {source.url} | fetched {source.fetched_at} | {source.extraction}\n{excerpt}"
                )
        text = "\n\n".join(blocks)
        if len(text) > max_chars:
            text = text[:max_chars].rsplit(" ", 1)[0] + "\n[context truncated]"
        return text

    def citation_block(self, only_ids: set[str] | None = None) -> str:
        web_sources = [
            source
            for source in self.web_sources
            if only_ids is None or source.id in only_ids
        ]
        local_chunks = [
            chunk
            for chunk in self.local_chunks
            if only_ids is None or chunk.id in only_ids
        ]
        lines = ["## Sources", ""]
        if web_sources:
            lines.append("### Web and primary reporting")
            lines.append("")
            for source in web_sources:
                title = (source.title or source.url).replace("[", "(").replace("]", ")")
                accessed = source.fetched_at[:10]
                query = source.query or "search"
                lines.append(
                    f"- [{source.id}] [{title}]({source.url}) - accessed {accessed}; query: {query}"
                )
            lines.append("")
        if local_chunks:
            lines.append("### Local research library")
            lines.append("")
            seen: set[tuple[str, str]] = set()
            for chunk in local_chunks:
                key = (chunk.source, chunk.section)
                if key in seen:
                    continue
                seen.add(key)
                indexed = chunk.ingested_at[:10] if chunk.ingested_at else "unknown"
                lines.append(
                    f"- [{chunk.id}] {chunk.source} - {chunk.section} (indexed {indexed})"
                )
            lines.append("")
        if not web_sources and not local_chunks:
            if only_ids:
                lines.append("- No cited sources matched the final draft.")
            else:
                lines.append("- No sources were retrieved for this draft.")
        return "\n".join(lines).rstrip() + "\n"


def normalize_url(url: str) -> str:
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return ""
    if parts.scheme.lower() not in {"http", "https"} or not parts.netloc:
        return ""
    query = [
        (key, value)
        for key, value in parse_qsl(parts.query, keep_blank_values=True)
        if not key.lower().startswith("utm_") and key.lower() not in {"fbclid", "gclid"}
    ]
    path = parts.path.rstrip("/") or "/"
    return urlunsplit(
        (parts.scheme.lower(), parts.netloc.lower(), path, urlencode(query), "")
    )


def _fallback_queries(topic: str) -> list[str]:
    cleaned = topic.strip().rstrip(".")
    year = datetime.now(timezone.utc).year
    return [
        f"{cleaned} policy analysis {year}",
        f"{cleaned} trade and investment data {year}",
        f"{cleaned} supply chain chokepoints {year}",
        f"{cleaned} risks and criticism {year}",
    ]


def generate_queries(
    topic: str,
    thesis_points: list[str],
    model: str | None = None,
    stub: bool = False,
) -> tuple[list[str], list[str]]:
    notes: list[str] = []
    fallback = _fallback_queries(topic)
    system = (
        "You design targeted web search queries for a geopolitical-economics researcher. "
        "Return exactly four lines, one query per line. No numbering, no quotes, no explanations. "
        "Each line must target a different angle: policy or legal action, trade or financial data, "
        "physical supply chains and chokepoints, and credible criticism or downside risk. "
        "Include the current year where useful. Keep each query under 18 words."
    )
    thesis_block = "\n".join(f"- {point}" for point in thesis_points)
    year = datetime.now(timezone.utc).year
    user = (
        "[[TASK:SEARCH_QUERIES]]\n"
        f"TOPIC: {topic}\n"
        f"THESIS BULLETS:\n{thesis_block or '- No explicit thesis supplied'}\n"
        f"YEAR: {year}"
    )
    try:
        llm = get_chat_model(
            model=model,
            temperature=0.4,
            num_predict=220,
            stub=stub,
        )
        output = invoke_text(llm, system, user)
        queries: list[str] = []
        for line in output.splitlines():
            cleaned = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            cleaned = re.sub(r"^query\s*\d+\s*[:.-]\s*", "", cleaned, flags=re.IGNORECASE)
            cleaned = cleaned.strip("\"'` ")
            if not cleaned or len(cleaned) < 5 or len(cleaned) > 180:
                continue
            if cleaned.startswith("[[") or cleaned.lower().startswith("here"):
                continue
            if cleaned.casefold() not in {item.casefold() for item in queries}:
                queries.append(cleaned)
            if len(queries) == 4:
                break
        if not queries:
            notes.append("Query generation returned no usable lines; used fallback queries.")
            queries = list(fallback)
        while len(queries) < 4:
            for candidate in fallback:
                if candidate.casefold() not in {item.casefold() for item in queries}:
                    queries.append(candidate)
                if len(queries) == 4:
                    break
        return queries[:4], notes
    except Exception as exc:
        notes.append(
            f"Query generation failed ({type(exc).__name__}: {exc}); used fallback queries."
        )
        return list(fallback), notes


def _import_ddgs() -> Any:
    try:
        from ddgs import DDGS
    except ImportError:
        from duckduckgo_search import DDGS
    return DDGS


def _clean_snippet(value: str) -> str:
    text = html_lib.unescape(value or "")
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _ddgs_text(ddgs: Any, query: str, max_results: int) -> list[dict[str, Any]]:
    try:
        return list(
            ddgs.text(
                query,
                region="us-en",
                safesearch="moderate",
                timelimit="y",
                max_results=max_results,
            )
            or []
        )
    except TypeError:
        return list(ddgs.text(query, max_results=max_results) or [])


def _simplified_query(query: str) -> str:
    value = re.sub(r"\b20\d{2}\b", " ", query)
    value = re.sub(
        r"\b(?:latest|current|policy responses|financial flows|risks and criticism)\b",
        " ",
        value,
        flags=re.IGNORECASE,
    )
    return re.sub(r"\s+", " ", value).strip(" -,:;")


def search_web(
    queries: list[str], max_results_per_query: int = 5
) -> tuple[list[WebSource], list[str]]:
    notes: list[str] = []
    try:
        DDGS = _import_ddgs()
    except ImportError as exc:
        return [], [f"DuckDuckGo library unavailable: {exc}"]
    candidates: list[WebSource] = []
    seen_urls: set[str] = set()
    for index, query in enumerate(queries):
        raw_results: list[dict[str, Any]] = []
        last_error = ""
        attempts = [query]
        simplified = _simplified_query(query)
        if simplified and simplified.casefold() != query.casefold():
            attempts.append(simplified)
        for attempt_index, attempt_query in enumerate(attempts):
            try:
                with DDGS() as ddgs:
                    raw_results = _ddgs_text(
                        ddgs, attempt_query, max_results_per_query
                    )
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                raw_results = []
            if raw_results:
                break
            if attempt_index < len(attempts) - 1:
                time.sleep(1.0)
        if not raw_results:
            notes.append(f"No web results for '{query}'.")
            if last_error:
                notes.append(f"Search failed for '{query}' ({last_error}).")
        for item in raw_results:
            url = str(item.get("href") or item.get("url") or "")
            normalized = normalize_url(url)
            if not normalized or normalized in seen_urls:
                continue
            seen_urls.add(normalized)
            title = _clean_snippet(str(item.get("title") or "")) or normalized
            snippet = _clean_snippet(str(item.get("body") or item.get("snippet") or ""))
            candidates.append(
                WebSource(
                    title=title[:240],
                    url=url,
                    query=query,
                    snippet=snippet[:1400],
                    text=snippet[:1400],
                    extraction="snippet",
                )
            )
        if index < len(queries) - 1:
            time.sleep(0.8)
    return candidates, notes


def _fetch_html(url: str, timeout: float = 18.0) -> str:
    request = urllib.request.Request(url, headers=REQUEST_HEADERS)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        content_type = (response.headers.get("Content-Type") or "").lower()
        if content_type and not any(
            marker in content_type for marker in ("html", "xml", "text/plain")
        ):
            raise ValueError(f"Unsupported content type: {content_type}")
        raw = response.read(4_000_000)
        charset = response.headers.get_content_charset() or "utf-8"
    try:
        return raw.decode(charset, errors="replace")
    except LookupError:
        return raw.decode("utf-8", errors="replace")


def extract_article(url: str, timeout: float = 18.0) -> tuple[str, str]:
    try:
        import trafilatura

        html = _fetch_html(url, timeout=timeout)
        text = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            favor_recall=True,
            url=url,
        )
        if text and len(text.strip()) >= 500:
            return text.strip(), "trafilatura"
        return "", "extraction-empty"
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"


def research_web(
    queries: list[str], max_sources: int = 6
) -> tuple[list[WebSource], list[str]]:
    candidates, notes = search_web(queries)
    if not candidates:
        return [], notes
    pool = candidates[: max_sources * 2]
    urls = [candidate.url for candidate in pool]
    extracted: list[tuple[str, str]] = []
    try:
        with ThreadPoolExecutor(max_workers=4) as executor:
            extracted = list(executor.map(extract_article, urls))
    except Exception as exc:
        notes.append(f"Parallel extraction failed: {type(exc).__name__}: {exc}")
        extracted = [("", "extraction-failed") for _ in urls]
    failures = 0
    for candidate, (text, status) in zip(pool, extracted):
        if text:
            candidate.text = text[:9000]
            candidate.extraction = "trafilatura"
        else:
            failures += 1
            candidate.text = (candidate.snippet or candidate.title)[:1800]
            candidate.extraction = "snippet"
    if failures:
        notes.append(
            f"{failures} article extractions failed; snippets were used instead."
        )
    selected: list[WebSource] = []
    seen_content: set[str] = set()
    for candidate in pool:
        fingerprint = hashlib.sha1(
            candidate.text[:400].lower().encode("utf-8", errors="replace")
        ).hexdigest()
        if fingerprint in seen_content:
            continue
        seen_content.add(fingerprint)
        selected.append(candidate)
        if len(selected) >= max_sources:
            break
    for index, source in enumerate(selected, start=1):
        source.id = f"S{index}"
    if not selected:
        notes.append("No usable web sources after deduplication.")
    return selected, notes


def _index_signature_note(stub: bool) -> list[str]:
    path = config.CHROMA_DIR / "index_state.json"
    if not path.exists():
        return []
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    stored = state.get("signature") or ""
    expected = "stub-hash-768" if stub else f"ollama:{config.EMBED_MODEL}"
    if stored and stored != expected:
        return [
            f"Local index signature is '{stored}' but this run expects '{expected}'; "
            "run 'python main.py ingest' with the same mode before trusting local retrieval."
        ]
    return []


def retrieve_local(
    query: str, top_k: int = 8, stub: bool = False
) -> tuple[list[LocalChunk], list[str]]:
    notes = _index_signature_note(stub)
    try:
        import chromadb

        client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
        try:
            collection = client.get_collection(name=config.COLLECTION_NAME)
        except Exception:
            return [], notes + [
                "Local index is empty. Run 'python main.py ingest' to index data/sources."
            ]
        total = collection.count()
        if total == 0:
            return [], notes + [
                "Local index is empty. Run 'python main.py ingest' to index data/sources."
            ]
        embeddings = get_embeddings(stub=stub)
        vector = embeddings.embed_query(query)
        result = collection.query(
            query_embeddings=[vector],
            n_results=min(top_k, total),
            include=["documents", "metadatas", "distances"],
        )
        documents = (result.get("documents") or [[]])[0] or []
        metadatas = (result.get("metadatas") or [[]])[0] or []
        distances = (result.get("distances") or [[]])[0] or []
        chunks: list[LocalChunk] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            if not document:
                continue
            metadata = metadata or {}
            score = 1.0 - float(distance) if distance is not None else 0.0
            chunks.append(
                LocalChunk(
                    id=f"L{len(chunks) + 1}",
                    text=str(document),
                    source=str(metadata.get("source", "")),
                    section=str(metadata.get("section", "")),
                    score=round(max(-1.0, min(1.0, score)), 4),
                    ingested_at=str(metadata.get("ingested_at", "")),
                )
            )
        return chunks, notes
    except Exception as exc:
        return [], notes + [
            f"Local retrieval failed ({type(exc).__name__}: {exc})."
        ]


def build_research_brief(
    topic: str,
    thesis_points: list[str],
    stub: bool = False,
    allow_web: bool = True,
    top_k: int = 8,
    model: str | None = None,
) -> ResearchBrief:
    config.ensure_dirs()
    thesis_points = [point.strip() for point in thesis_points if point.strip()]
    queries, notes = generate_queries(
        topic, thesis_points, model=model, stub=stub
    )
    web_sources: list[WebSource] = []
    if allow_web:
        web_sources, web_notes = research_web(queries)
        notes.extend(web_notes)
    else:
        notes.append("Web research skipped (--no-web).")
    local_query = topic + " " + " ".join(thesis_points)
    local_chunks, local_notes = retrieve_local(local_query, top_k=top_k, stub=stub)
    notes.extend(local_notes)
    if not web_sources and not local_chunks:
        notes.append(
            "No evidence was retrieved. The outline and draft must avoid new factual claims."
        )
    return ResearchBrief(
        topic=topic,
        thesis_points=thesis_points,
        queries=queries,
        local_chunks=local_chunks,
        web_sources=web_sources,
        notes=notes,
    )

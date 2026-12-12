from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from . import config
from .llm import get_embeddings

SUPPORTED_EXTENSIONS = {".md", ".markdown", ".txt", ".pdf", ".docx"}
EMBED_BATCH_SIZE = 24
UPSERT_BATCH_SIZE = 64


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _clean_text(text: str) -> str:
    value = (text or "").replace("\x00", " ")
    value = value.replace("\r\n", "\n").replace("\r", "\n")
    value = re.sub(r"<!--.*?-->", " ", value, flags=re.DOTALL)
    value = re.sub(r"[ \t]+\n", "\n", value)
    value = re.sub(r"\n{3,}", "\n\n", value)
    return value.strip()


def _load_markdown(path: Path) -> list[tuple[str, str]]:
    text = _clean_text(path.read_text(encoding="utf-8", errors="replace"))
    sections: list[tuple[str, str]] = []
    current = "document"
    buffer: list[str] = []
    for line in text.splitlines():
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", line)
        if heading:
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current, body))
            buffer = []
            current = heading.group(2).strip() or "document"
        else:
            buffer.append(line)
    body = "\n".join(buffer).strip()
    if body:
        sections.append((current, body))
    return sections


def _load_text(path: Path) -> list[tuple[str, str]]:
    text = _clean_text(path.read_text(encoding="utf-8", errors="replace"))
    return [("document", text)] if text else []


def _load_pdf(path: Path) -> list[tuple[str, str]]:
    import pymupdf

    sections: list[tuple[str, str]] = []
    document = pymupdf.open(str(path))
    try:
        for page_number, page in enumerate(document, start=1):
            text = _clean_text(page.get_text("text"))
            if len(text) >= 20:
                sections.append((f"Page {page_number}", text))
    finally:
        document.close()
    return sections


def _load_docx(path: Path) -> list[tuple[str, str]]:
    from docx import Document
    from docx.oxml.ns import qn
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    document = Document(str(path))
    sections: list[tuple[str, str]] = []
    current = "document"
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        body = _clean_text("\n".join(buffer))
        if body:
            sections.append((current, body))
        buffer = []

    for child in document.element.body.iterchildren():
        if child.tag == qn("w:p"):
            paragraph = Paragraph(child, document)
            style = paragraph.style.name if paragraph.style is not None else ""
            text = paragraph.text.strip()
            if not text:
                continue
            if style.lower().startswith("heading"):
                flush()
                current = text
            else:
                buffer.append(text)
        elif child.tag == qn("w:tbl"):
            table = Table(child, document)
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    buffer.append(" | ".join(cells))
    flush()
    return sections


def _sections_for(path: Path) -> list[tuple[str, str]]:
    suffix = path.suffix.lower()
    if suffix in {".md", ".markdown"}:
        return _load_markdown(path)
    if suffix == ".txt":
        return _load_text(path)
    if suffix == ".pdf":
        return _load_pdf(path)
    if suffix == ".docx":
        return _load_docx(path)
    return []


def _tail(text: str, size: int) -> str:
    if size <= 0 or not text:
        return ""
    tail = text[-size:]
    cut = tail.find(" ")
    if cut > 0:
        tail = tail[cut + 1 :]
    return tail


def chunk_text(text: str, max_chars: int = 1200, overlap: int = 200) -> list[str]:
    value = _clean_text(text)
    if not value:
        return []
    if len(value) <= max_chars:
        return [value]
    units = [
        unit.strip()
        for unit in re.split(r"(?<=[.!?])\s+|\n{2,}", value)
        if unit.strip()
    ]
    chunks: list[str] = []
    current = ""
    for unit in units:
        if len(unit) > max_chars:
            if current:
                chunks.append(current.strip())
                current = ""
            for start in range(0, len(unit), max_chars):
                piece = unit[start : start + max_chars].strip()
                if piece:
                    chunks.append(piece)
            continue
        if not current:
            current = unit
        elif len(current) + 1 + len(unit) <= max_chars:
            current = current + " " + unit
        else:
            chunks.append(current.strip())
            previous = _tail(current, overlap)
            current = (previous + " " + unit).strip() if previous else unit
    if current.strip():
        chunks.append(current.strip())
    return [chunk for chunk in chunks if chunk]


def _page_from_section(section: str) -> int | None:
    match = re.match(r"^page\s+(\d+)$", section.strip(), re.IGNORECASE)
    return int(match.group(1)) if match else None


def collect_file_records(path: Path, digest: str) -> list[dict[str, Any]]:
    ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    relative = path.relative_to(config.SOURCES_DIR).as_posix()
    records: list[dict[str, Any]] = []
    index = 0
    for section, body in _sections_for(path):
        for chunk in chunk_text(body):
            metadata: dict[str, Any] = {
                "source": relative,
                "filename": path.name,
                "title": path.stem,
                "section": section or "document",
                "chunk_index": index,
                "ingested_at": ingested_at,
                "sha256": digest,
                "kind": path.suffix.lower().lstrip("."),
            }
            page = _page_from_section(section)
            if page is not None:
                metadata["page"] = page
            records.append(
                {
                    "id": f"{digest[:16]}-{index:05d}",
                    "text": chunk,
                    "metadata": metadata,
                }
            )
            index += 1
    return records


def source_files() -> list[Path]:
    if not config.SOURCES_DIR.exists():
        return []
    return sorted(
        path
        for path in config.SOURCES_DIR.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _client() -> Any:
    import chromadb

    return chromadb.PersistentClient(path=str(config.CHROMA_DIR))


def _get_collection(client: Any) -> Any:
    try:
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
            embedding_function=None,
        )
    except (TypeError, ValueError):
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )


def _state_path() -> Path:
    return config.CHROMA_DIR / "index_state.json"


def _load_state() -> dict[str, Any]:
    path = _state_path()
    if not path.exists():
        return {"signature": "", "files": {}}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {"signature": "", "files": {}}
    if not isinstance(payload, dict) or "files" not in payload:
        return {"signature": "", "files": {}}
    return payload


def _save_state(state: dict[str, Any]) -> None:
    path = _state_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    temporary.replace(path)


def ingest_all(
    reset: bool = False,
    stub: bool = False,
    progress: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    config.ensure_dirs()
    signature = "stub-hash-768" if stub else f"ollama:{config.EMBED_MODEL}"
    state = _load_state()
    files = source_files()
    report: dict[str, Any] = {
        "signature": signature,
        "files_seen": len(files),
        "indexed": [],
        "skipped": [],
        "empty": [],
        "errors": [],
        "pruned": [],
        "chunks": 0,
    }
    if not files:
        report["errors"].append(
            {"source": "", "error": "No supported files found in data/sources."}
        )
        return report

    must_reset = reset or state.get("signature") != signature
    client = _client()
    if must_reset:
        try:
            client.delete_collection(config.COLLECTION_NAME)
        except Exception:
            pass
        state = {"signature": signature, "files": {}}
    state["signature"] = signature
    collection = _get_collection(client)
    embeddings = get_embeddings(stub=stub)

    current_sources: set[str] = set()
    for path in files:
        relative = path.relative_to(config.SOURCES_DIR).as_posix()
        current_sources.add(relative)
        digest = sha256_file(path)
        prior = state["files"].get(relative)
        if prior and prior.get("sha256") == digest:
            report["skipped"].append(relative)
            if progress:
                progress(relative, "skipped")
            continue
        try:
            records = collect_file_records(path, digest)
            if not records:
                try:
                    collection.delete(where={"source": relative})
                except Exception:
                    pass
                state["files"][relative] = {
                    "sha256": digest,
                    "chunks": 0,
                    "indexed_at": datetime.now(timezone.utc).isoformat(
                        timespec="seconds"
                    ),
                }
                report["empty"].append(relative)
                if progress:
                    progress(relative, "empty")
                continue
            vectors: list[list[float]] = []
            texts = [record["text"] for record in records]
            for start in range(0, len(texts), EMBED_BATCH_SIZE):
                vectors.extend(
                    embeddings.embed_documents(texts[start : start + EMBED_BATCH_SIZE])
                )
            if len(vectors) != len(records):
                raise RuntimeError(
                    f"Embedding count mismatch: {len(vectors)} vectors for {len(records)} chunks"
                )
            try:
                collection.delete(where={"source": relative})
            except Exception:
                pass
            for start in range(0, len(records), UPSERT_BATCH_SIZE):
                batch = records[start : start + UPSERT_BATCH_SIZE]
                collection.upsert(
                    ids=[record["id"] for record in batch],
                    documents=[record["text"] for record in batch],
                    metadatas=[record["metadata"] for record in batch],
                    embeddings=vectors[start : start + UPSERT_BATCH_SIZE],
                )
            state["files"][relative] = {
                "sha256": digest,
                "chunks": len(records),
                "indexed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
            report["chunks"] += len(records)
            report["indexed"].append(
                {"source": relative, "chunks": len(records)}
            )
            if progress:
                progress(relative, "indexed")
        except Exception as exc:
            state["files"].pop(relative, None)
            report["errors"].append(
                {"source": relative, "error": f"{type(exc).__name__}: {exc}"}
            )
            if progress:
                progress(relative, "error")

    for relative in list(state["files"].keys()):
        if relative in current_sources:
            continue
        try:
            collection.delete(where={"source": relative})
        except Exception:
            pass
        state["files"].pop(relative, None)
        report["pruned"].append(relative)

    _save_state(state)
    return report

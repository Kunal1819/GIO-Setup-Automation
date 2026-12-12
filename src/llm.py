from __future__ import annotations

import hashlib
import json
import math
import re
import urllib.request
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from . import config


class OllamaUnavailable(RuntimeError):
    pass


def check_ollama(timeout: float = 4.0) -> tuple[bool, list[str], str]:
    url = config.OLLAMA_BASE_URL + "/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8", errors="replace"))
    except Exception as exc:
        return False, [], str(exc)
    models: list[str] = []
    for item in payload.get("models", []) or []:
        name = item.get("name") or item.get("model")
        if name:
            models.append(str(name))
    return True, models, ""


def _model_present(models: list[str], wanted: str) -> bool:
    if wanted in models:
        return True
    if ":" not in wanted:
        return any(item.split(":", 1)[0] == wanted for item in models)
    return False


def resolve_model(requested: str | None = None) -> tuple[str, list[str]]:
    wanted = requested or config.PRIMARY_MODEL
    ok, models, error = check_ollama()
    if not ok:
        raise OllamaUnavailable(
            f"Ollama is not reachable at {config.OLLAMA_BASE_URL}. "
            "Start it with 'ollama serve' or open the Ollama app. "
            f"Details: {error}"
        )
    if _model_present(models, wanted):
        return wanted, models
    candidates: tuple[str, ...] = ()
    if wanted == config.PRIMARY_MODEL:
        candidates = config.FALLBACK_MODELS
    for candidate in candidates:
        if _model_present(models, candidate):
            return candidate, models
    available = ", ".join(models) if models else "none"
    raise OllamaUnavailable(
        f"Model '{wanted}' is not installed. Run 'ollama pull {wanted}'. "
        f"Installed models: {available}"
    )


def ensure_embed_model() -> None:
    ok, models, error = check_ollama()
    if not ok:
        raise OllamaUnavailable(
            f"Ollama is not reachable at {config.OLLAMA_BASE_URL}. Details: {error}"
        )
    if not _model_present(models, config.EMBED_MODEL):
        raise OllamaUnavailable(
            f"Embedding model '{config.EMBED_MODEL}' is not installed. "
            f"Run 'ollama pull {config.EMBED_MODEL}'."
        )


THINK_BLOCK = re.compile(r"<(think|thinking)>.*?</\1>", re.IGNORECASE | re.DOTALL)


def clean_llm_output(text: Any) -> str:
    value = str(text or "")
    value = THINK_BLOCK.sub("", value)
    value = value.strip()
    if value.startswith("```"):
        value = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", value)
        value = re.sub(r"\s*```$", "", value)
    value = value.replace("\r\n", "\n").strip()
    return value


def get_chat_model(
    model: str | None = None,
    temperature: float = 0.7,
    num_predict: int = 2000,
    stub: bool = False,
    num_ctx: int | None = None,
) -> Any:
    name = model or (config.PRIMARY_MODEL if not stub else "stub")
    if stub:
        return StubChat(name)
    from langchain_ollama import ChatOllama

    kwargs: dict[str, Any] = {
        "model": name,
        "base_url": config.OLLAMA_BASE_URL,
        "temperature": temperature,
        "num_ctx": num_ctx or config.NUM_CTX,
        "num_predict": num_predict,
    }
    if "qwen3" in name.lower():
        kwargs["reasoning"] = False
    return ChatOllama(**kwargs)


def invoke_text(llm: Any, system: str, user: str) -> str:
    system_text = system.strip()
    model_name = str(getattr(llm, "model", "") or "")
    if "qwen3" in model_name.lower() and "/no_think" not in system_text:
        system_text += "\n\n/no_think"
    response = llm.invoke([("system", system_text), ("human", user)])
    content = getattr(response, "content", response)
    if isinstance(content, list):
        pieces: list[str] = []
        for item in content:
            if isinstance(item, dict):
                pieces.append(str(item.get("text", "")))
            else:
                pieces.append(str(item))
        content = "".join(pieces)
    return clean_llm_output(content)


class HashEmbeddings:
    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dimensions
        tokens = re.findall(r"[a-z0-9']+", str(text).lower())
        for token in tokens:
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dimensions
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm == 0.0:
            vector[0] = 1.0
            norm = 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embeddings(stub: bool = False, model: str | None = None) -> Any:
    if stub:
        return HashEmbeddings()
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(
        model=model or config.EMBED_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def _prompt_text(messages: Any) -> str:
    parts: list[str] = []
    for message in messages:
        if isinstance(message, tuple) and len(message) >= 2:
            content = message[1]
        else:
            content = getattr(message, "content", message)
        if isinstance(content, list):
            chunks: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    chunks.append(str(item.get("text", "")))
                else:
                    chunks.append(str(item))
            content = "".join(chunks)
        parts.append(str(content))
    return "\n".join(parts)


def _field(prompt: str, label: str) -> str:
    match = re.search(rf"(?m)^{re.escape(label)}:\s*(.+)$", prompt)
    return match.group(1).strip() if match else ""


class StubChat:
    def __init__(self, model: str = "stub") -> None:
        self.model = model

    def invoke(self, messages: Any) -> SimpleNamespace:
        prompt = _prompt_text(messages)
        if "[[TASK:SEARCH_QUERIES]]" in prompt:
            answer = self._queries(prompt)
        elif "[[TASK:OUTLINE]]" in prompt:
            answer = self._outline(prompt)
        elif "[[TASK:SECTION]]" in prompt:
            answer = self._section(prompt)
        elif "[[TASK:EDIT]]" in prompt:
            answer = self._article(prompt)
        else:
            answer = "Stub response."
        return SimpleNamespace(content=answer)

    def _queries(self, prompt: str) -> str:
        topic = _field(prompt, "TOPIC") or "geopolitics"
        year = datetime.now(timezone.utc).year
        return "\n".join(
            [
                f"{topic} trade data {year}",
                f"{topic} policy analysis {year}",
                f"{topic} supply chain risk {year}",
                f"{topic} latest developments {year}",
            ]
        )

    def _outline(self, prompt: str) -> str:
        topic = _field(prompt, "TOPIC") or "The New Economic Map"
        thesis_match = re.search(
            r"(?ms)^THESIS BULLETS:\s*\n(.*?)(?:\nEVIDENCE:|\nTARGET_WORDS:|\Z)",
            prompt,
        )
        thesis_lines: list[str] = []
        if thesis_match:
            for line in thesis_match.group(1).splitlines():
                cleaned = line.strip().lstrip("-*0123456789. ").strip()
                if cleaned:
                    thesis_lines.append(cleaned)
        thesis = " ".join(thesis_lines) or (
            "The policy contest is really a contest over who can keep industrial capacity running."
        )
        return "\n".join(
            [
                f"# {topic}: The Squeeze Behind the Headlines",
                f"Thesis: {thesis}",
                "",
                "## Section 1: The Policy Trigger",
                "- Claim: The announced policy changed the bargaining position of the main actors.",
                "- Evidence: Use the strongest dated fact in the evidence packet.",
                "- Counterpoint: Implementation capacity is uneven across agencies and firms.",
                "",
                "## Section 2: Who Controls the Chokepoint",
                "- Claim: Control over permits and processing matters more than headline reserves.",
                "- Evidence: Anchor the claim in a named facility, route, or licensing step.",
                "- Counterpoint: Substitution is possible but slower than ministers imply.",
                "",
                "## Section 3: The Numbers Behind the Squeeze",
                "- Claim: The market impact depends on volumes, prices, and lead times.",
                "- Evidence: Use only figures that appear in the packet.",
                "- Counterpoint: Aggregate figures hide firm-level exposure.",
                "",
                "## Section 4: Allies, Substitutes, and Timing",
                "- Claim: Friendly sourcing cannot close a capacity gap on a political timetable.",
                "- Evidence: Compare announced projects with actual processing capacity.",
                "- Counterpoint: A price floor or stockpile can buy time.",
                "",
                "## Counter-argument and Risk",
                "- Claim: The strongest objection is that markets adapt faster than planners expect.",
                "- Evidence: Weigh the evidence for faster substitution.",
                "- Counterpoint: Adaptation still requires capital, permits, and skilled labor.",
                "",
                "## Strategic Takeaway",
                "- Claim: Watch the licensing queue and the first deliveries, not the communique.",
                "- Evidence: Tie the conclusion to the strongest observed change.",
                "- Counterpoint: A single policy reversal can reset the timetable.",
            ]
        )

    def _section(self, prompt: str) -> str:
        topic = _field(prompt, "TOPIC") or "this policy contest"
        heading = _field(prompt, "SECTION_HEADING") or "the pressure point"
        evidence_match = re.search(
            r"EVIDENCE PACKET:\s*(.*?)(?:\n\nPREVIOUS_SECTION_ENDING:|\Z)",
            prompt,
            re.DOTALL,
        )
        evidence_text = evidence_match.group(1) if evidence_match else ""
        ids: list[str] = []
        for citation in re.findall(r"\[(?:S|L)\d+\]", evidence_text):
            if citation not in ids:
                ids.append(citation)
        cite = (" " + ids[0]) if ids else ""
        paragraphs = [
            f"{topic} is a bargaining problem, not a morality play.{cite} The actors with permits, capital, and patience set the pace.",
            f"Anyone watching {heading} should track the paperwork, the shipping schedule, and the balance sheets of the firms that must comply, because those details decide whether a political announcement becomes an industrial fact.{cite}",
            f"The constraint is physical before it is rhetorical.{cite} Mines, refining lines, and qualified engineers cannot be ordered from a catalog, and allies cannot substitute for missing capacity by issuing another communique.{cite}",
            f"Watch the licensing queue, not the press release.{cite} That is where the next surprise will surface.",
        ]
        return "\n\n".join(paragraphs)

    def _article(self, prompt: str) -> str:
        match = re.search(r"<<<ARTICLE>>>\s*(.*?)\s*<<<END_ARTICLE>>>", prompt, re.DOTALL)
        if match:
            return match.group(1).strip()
        return prompt.strip()

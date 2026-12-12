from __future__ import annotations

import math
import re
import statistics
from dataclasses import dataclass, field
from typing import Any

BANNED_TERMS = [
    "delve",
    "tapestry",
    "testament",
    "crucial",
    "pivotal",
    "landscape",
    "underscore",
    "moreover",
    "furthermore",
    "in conclusion",
    "it is important to note",
    "in today's fast-paced",
    "game-changer",
    "game changer",
    "nuanced",
    "multifaceted",
]

BANNED_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("tapestry", re.compile(r"\btapestr(?:y|ies)\b", re.IGNORECASE)),
    ("testament", re.compile(r"\btestament\b", re.IGNORECASE)),
    ("crucial", re.compile(r"\bcrucial(?:ly)?\b", re.IGNORECASE)),
    ("pivotal", re.compile(r"\bpivotal(?:ly)?\b", re.IGNORECASE)),
    ("landscape", re.compile(r"\blandscapes?\b", re.IGNORECASE)),
    ("underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.IGNORECASE)),
    ("moreover", re.compile(r"\bmoreover\b", re.IGNORECASE)),
    ("furthermore", re.compile(r"\bfurthermore\b", re.IGNORECASE)),
    ("in conclusion", re.compile(r"\bin\s+conclusion\b", re.IGNORECASE)),
    (
        "it is important to note",
        re.compile(r"\bit(?:'s| is)\s+important\s+to\s+note\b", re.IGNORECASE),
    ),
    (
        "in today's fast-paced",
        re.compile(r"\bin\s+today['’]s\s+fast[-\s]paced\b", re.IGNORECASE),
    ),
    ("game-changer", re.compile(r"\bgame[-\s]?changers?\b", re.IGNORECASE)),
    ("nuanced", re.compile(r"\bnuanced\b", re.IGNORECASE)),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.IGNORECASE)),
    (
        "not just X, but Y",
        re.compile(r"\bnot\s+just\b[^.!?\n]{0,90}?\bbut\b", re.IGNORECASE),
    ),
]

SOFT_FLAGS = [
    "shed light on",
    "in the realm of",
    "serves as a",
    "stands as a",
    "it is worth noting",
    "at the end of the day",
    "navigate the complexities",
]

STYLE_GUIDE = """
VOICE
- Write as a sharp, independent geopolitical-economics analyst who has read the filings and distrusts press releases.
- Use first person sparingly. Prefer named actors, institutions, dates, routes, and figures.
- Active voice by default. Short declaratives can carry the argument; longer sentences should do real causal work.
- No throat-clearing. Open with a claim, a fact, or a scene.

RHYTHM
- Mix 5-8 word punchy assertions with 22-32 word multi-clause analytical sentences.
- Every few paragraphs, include a 3-6 word fragment or a very short declarative. Let it land the point.
- Avoid runs of sentences with similar length. Vary paragraph shape.
- Do not end sections with a neat three-bullet summary. End on a specific observation or tension.
- Do not use symmetrical constructions such as "not just X, but Y" or "not only X but also Y".
- Avoid stock transitions and filler. Let the evidence create the link.

BANNED TERMS AND PHRASES
delve, tapestry, testament, crucial, pivotal, landscape, underscore, moreover, furthermore,
in conclusion, it is important to note, in today's fast-paced, game-changer, game changer,
nuanced, multifaceted, and all "not just X, but Y" templates.

EVIDENCE DISCIPLINE
- Every statistic, percentage, currency amount, and date must appear in the evidence packet or the author's thesis bullets.
- If a number is not supported, remove the claim instead of estimating.
- Keep citation markers such as [S#] and [L#] attached to the claims they support.
- Never invent quotes, events, officials, or source titles.
""".strip()


@dataclass
class BannedHit:
    term: str
    count: int
    contexts: list[str] = field(default_factory=list)


@dataclass
class StyleReport:
    word_count: int
    sentence_count: int
    mean_sentence_length: float
    sentence_std: float
    burstiness: float
    ttr: float
    short_sentence_pct: float
    long_sentence_pct: float
    banned_hits: list[BannedHit]
    bullet_section_count: int
    sentence_lengths: list[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "word_count": self.word_count,
            "sentence_count": self.sentence_count,
            "mean_sentence_length": round(self.mean_sentence_length, 2),
            "sentence_std": round(self.sentence_std, 2),
            "burstiness": round(self.burstiness, 3),
            "ttr": round(self.ttr, 3),
            "short_sentence_pct": round(self.short_sentence_pct, 1),
            "long_sentence_pct": round(self.long_sentence_pct, 1),
            "bullet_section_count": self.bullet_section_count,
            "banned_hits": [
                {"term": hit.term, "count": hit.count, "contexts": hit.contexts}
                for hit in self.banned_hits
            ],
            "sentence_lengths": self.sentence_lengths,
        }


WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9'’\-]*")
ABBREVIATIONS = [
    ("U.S.", "US"),
    ("U.K.", "UK"),
    ("U.N.", "UN"),
    ("E.U.", "EU"),
    ("Inc.", "Inc"),
    ("Ltd.", "Ltd"),
    ("Co.", "Co"),
    ("Dr.", "Dr"),
    ("Mr.", "Mr"),
    ("Ms.", "Ms"),
    ("vs.", "vs"),
    ("etc.", "etc"),
    ("e.g.", "eg"),
    ("i.e.", "ie"),
]


def _protect_abbreviations(text: str) -> tuple[str, dict[str, str]]:
    placeholders: dict[str, str] = {}
    protected = text
    for index, (original, _) in enumerate(ABBREVIATIONS):
        token = f"\u0000ABBR{index}\u0000"
        if original in protected:
            protected = protected.replace(original, token)
            placeholders[token] = original
    return protected, placeholders


def _restore_abbreviations(text: str, placeholders: dict[str, str]) -> str:
    for token, original in placeholders.items():
        text = text.replace(token, original)
    return text


def _split_raw_sentences(text: str) -> list[str]:
    protected, placeholders = _protect_abbreviations(text)
    parts = re.split(r"(?<=[.!?])\s+", protected)
    return [
        _restore_abbreviations(part, placeholders).strip()
        for part in parts
        if part.strip()
    ]


def _normalize_quotes(text: str) -> str:
    return (
        text.replace("’", "'")
        .replace("‘", "'")
        .replace("“", '"')
        .replace("”", '"')
    )


def find_banned(text: str) -> list[BannedHit]:
    value = _normalize_quotes(text or "")
    hits: list[BannedHit] = []
    for label, pattern in BANNED_PATTERNS:
        matches = list(pattern.finditer(value))
        if not matches:
            continue
        contexts = []
        for match in matches[:3]:
            start = max(0, match.start() - 45)
            end = min(len(value), match.end() + 45)
            contexts.append(re.sub(r"\s+", " ", value[start:end]).strip())
        hits.append(BannedHit(label, len(matches), contexts))
    return hits


def banned_total(hits: list[BannedHit]) -> int:
    return sum(hit.count for hit in hits)


def prose_only(text: str) -> str:
    value = re.sub(r"<!--.*?-->", " ", text or "", flags=re.DOTALL)
    value = re.sub(r"```.*?```", " ", value, flags=re.DOTALL)
    lines: list[str] = []
    for line in value.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            continue
        if re.match(r"^[-*+]\s+", stripped):
            continue
        if re.match(r"^\d+\.\s+", stripped):
            continue
        if stripped.startswith("|"):
            continue
        if re.match(r"^[-*_]{3,}$", stripped):
            continue
        stripped = re.sub(r"^>\s?", "", stripped)
        lines.append(stripped)
    value = " ".join(lines)
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", value)
    value = re.sub(r"https?://\S+", " ", value)
    value = re.sub(r"\[(?:S|L)\d+\]", " ", value)
    for original, replacement in ABBREVIATIONS:
        value = value.replace(original, replacement)
    return re.sub(r"\s+", " ", value).strip()


def split_sentences(text: str, clean: bool = True) -> list[str]:
    value = prose_only(text) if clean else text
    parts = re.split(r"(?<=[.!?])\s+", value)
    sentences: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if len(WORD_RE.findall(part)) < 3:
            continue
        sentences.append(part)
    return sentences


def word_count(text: str) -> int:
    return len(WORD_RE.findall(text or ""))


def detect_section_end_bullets(text: str) -> int:
    sections = re.split(r"(?m)^#{1,6}\s+.*$", text or "")
    count = 0
    for section in sections:
        lines = [line.strip() for line in section.splitlines() if line.strip()]
        if not lines:
            continue
        if re.match(r"^([-*+]|\d+\.)\s+", lines[-1]):
            count += 1
    return count


def analyze_text(text: str) -> StyleReport:
    sentences = split_sentences(text)
    lengths = [word_count(sentence) for sentence in sentences]
    mean_length = statistics.fmean(lengths) if lengths else 0.0
    std_length = statistics.pstdev(lengths) if len(lengths) > 1 else 0.0
    burstiness = (std_length / mean_length) if mean_length else 0.0
    words = [match.group(0).lower() for match in WORD_RE.finditer(prose_only(text))]
    ttr = (len(set(words)) / len(words)) if words else 0.0
    short_count = sum(1 for length in lengths if length <= 8)
    long_count = sum(1 for length in lengths if length >= 22)
    hits = find_banned(text)
    return StyleReport(
        word_count=word_count(prose_only(text)),
        sentence_count=len(lengths),
        mean_sentence_length=mean_length,
        sentence_std=std_length,
        burstiness=burstiness,
        ttr=ttr,
        short_sentence_pct=(100.0 * short_count / len(lengths)) if lengths else 0.0,
        long_sentence_pct=(100.0 * long_count / len(lengths)) if lengths else 0.0,
        banned_hits=hits,
        bullet_section_count=detect_section_end_bullets(text),
        sentence_lengths=lengths,
    )


def _replace_case(match_text: str, replacement: str) -> str:
    if not match_text:
        return replacement
    if match_text.isupper():
        return replacement.upper()
    if match_text[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _replace(pattern: str, replacement: str, text: str) -> str:
    compiled = re.compile(pattern, re.IGNORECASE)
    return compiled.sub(
        lambda match: _replace_case(match.group(0), replacement),
        text,
    )


def _capitalize_sentence_starts(text: str) -> str:
    placeholders: dict[str, str] = {}
    protected = text
    for index, (original, _) in enumerate(ABBREVIATIONS):
        token = f"\u0000ABBR{index}\u0000"
        if original in protected:
            protected = protected.replace(original, token)
            placeholders[token] = original
    protected = re.sub(
        r"(^|[.!?]\s+|\n)([a-z])",
        lambda match: match.group(1) + match.group(2).upper(),
        protected,
    )
    for token, original in placeholders.items():
        protected = protected.replace(token, original)
    return re.sub(
        r"\b(U\.S\.|U\.K\.|U\.N\.|E\.U\.)\s+"
        r"(And|Or|But|Can|Cannot|Could|Has|Have|Is|Are|Was|Were|Will|Would|"
        r"Should|May|Might|Must|Imported|Imports|Controls|Accounted|Produces)\b",
        lambda match: match.group(1) + " " + match.group(2).lower(),
        protected,
    )


def sanitize_discourse_markers(text: str) -> str:
    value = text or ""
    replacements = [
        (r"\bdelves\s+into\b", "examines"),
        (r"\bdelved\s+into\b", "examined"),
        (r"\bdelving\s+into\b", "examining"),
        (r"\bdelve\s+into\b", "examine"),
        (r"\bdelves\b", "examines"),
        (r"\bdelved\b", "examined"),
        (r"\bdelving\b", "examining"),
        (r"\bdelve\b", "examine"),
        (r"\btapestries\b", "fabrics"),
        (r"\btapestry\b", "fabric"),
        (r"\btestament\b", "evidence"),
        (r"\bcrucially\b", "above all"),
        (r"\bcrucial\b", "central"),
        (r"\bpivotally\b", "decisively"),
        (r"\bpivotal\b", "decisive"),
        (r"\blandscapes\b", "terrains"),
        (r"\blandscape\b", "terrain"),
        (r"\bunderscoring\b", "highlighting"),
        (r"\bunderscored\b", "highlighted"),
        (r"\bunderscores\b", "highlights"),
        (r"\bunderscore\b", "highlight"),
        (r"\bmoreover\b", "Beyond that"),
        (r"\bfurthermore\b", "Beyond that"),
        (r"\bin\s+conclusion\b", "The bottom line"),
        (r"\bit(?:'s| is)\s+important\s+to\s+note(?:\s+that)?\b", "Note that"),
        (r"\bin\s+today['’]s\s+fast[-\s]paced(?:\s+\w+)?\b", "Today"),
        (r"\bgame[-\s]?changers\b", "shifts"),
        (r"\bgame[-\s]?changer\b", "shift"),
        (r"\bnuanced\b", "layered"),
        (r"\bmultifaceted\b", "many-sided"),
    ]
    for pattern, replacement in replacements:
        value = _replace(pattern, replacement, value)
    value = re.sub(
        r"\b(?:not\s+just|not\s+only)\s+([^.!?;\n]{1,90}?)\s*,?\s*but\s+"
        r"(?:also\s+)?([^.!?;\n]{1,90})",
        lambda match: (
            f"{match.group(1).strip()} as well as {match.group(2).strip()}"
        ),
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"[ \t]{2,}", " ", value)
    value = re.sub(r"\s+([,.;:!?])", r"\1", value)
    value = _capitalize_sentence_starts(value)
    return value.strip()


NUM_RE = re.compile(
    r"(?<![\w./-])(?:(?:US|A|C|AU)\$|\$|€|£|¥)?\s?-?\d[\d,]*(?:\.\d+)?"
    r"\s?(?:%|percent|percentage points?|bps|basis points?|billion|million|trillion|bn|mn|tn)?",
    re.IGNORECASE,
)


def _numeric_core(raw: str) -> str:
    core = re.sub(r"[^0-9.,]", "", raw).replace(",", "").rstrip(".")
    if not core:
        return ""
    try:
        number = float(core)
    except ValueError:
        return core
    return f"{number:g}"


def numeric_claims(text: str) -> list[dict[str, str]]:
    value = re.sub(r"<!--.*?-->", " ", text or "", flags=re.DOTALL)
    value = re.sub(r"\[(?:S|L)\d+\]", " ", value)
    value = re.sub(r"https?://\S+", " ", value)
    lines = []
    for line in value.splitlines():
        stripped = line.strip()
        if stripped.startswith("#") or stripped.startswith("|"):
            continue
        lines.append(line)
    value = " ".join(lines)
    claims: list[dict[str, str]] = []
    for match in NUM_RE.finditer(value):
        raw = match.group(0).strip()
        core = _numeric_core(raw)
        if not core:
            continue
        digits = core.replace(".", "").replace("-", "")
        has_unit = bool(
            re.search(
                r"[$€£¥%]|percent|percentage|bps|basis|billion|million|trillion|bn|mn|tn",
                raw,
                re.IGNORECASE,
            )
        )
        if len(digits) < 2 and not has_unit:
            continue
        if len(digits) > 15:
            continue
        context = value[max(0, match.start() - 70) : match.end() + 70]
        claims.append(
            {
                "value": raw,
                "core": core,
                "context": re.sub(r"\s+", " ", context).strip(),
            }
        )
    return claims


def supported_numeric_cores(evidence: str) -> set[str]:
    return {claim["core"] for claim in numeric_claims(evidence)}


def unsupported_numeric_claims(draft: str, evidence: str) -> list[dict[str, str]]:
    supported = supported_numeric_cores(evidence)
    return [claim for claim in numeric_claims(draft) if claim["core"] not in supported]


def remove_claims_from_text(
    text: str, cores: set[str] | list[str]
) -> tuple[str, list[str]]:
    if not cores:
        return text, []
    targets = set(cores)
    removed: list[str] = []
    output_lines: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            output_lines.append(line)
            continue
        sentences = _split_raw_sentences(stripped)
        kept: list[str] = []
        for sentence in sentences:
            sentence_claims = numeric_claims(sentence)
            if any(claim["core"] in targets for claim in sentence_claims):
                removed.append(sentence)
            else:
                kept.append(sentence)
        output_lines.append(" ".join(kept))
    result = "\n".join(output_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result + "\n", removed


def remove_duplicate_sentences(
    text: str, min_words: int = 6
) -> tuple[str, list[str]]:
    seen: set[str] = set()
    removed: list[str] = []
    output_lines: list[str] = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or stripped.startswith("|"):
            output_lines.append(line)
            continue
        sentences = _split_raw_sentences(stripped)
        kept: list[str] = []
        for sentence in sentences:
            normalized = re.sub(r"\[[SL]\d+\]", " ", sentence.lower())
            normalized = re.sub(r"[^a-z0-9']+", " ", normalized)
            normalized = re.sub(r"\s+", " ", normalized).strip()
            if len(WORD_RE.findall(sentence)) >= min_words and normalized:
                if normalized in seen:
                    removed.append(sentence.strip())
                    continue
                seen.add(normalized)
            kept.append(sentence)
        output_lines.append(" ".join(kept))
    result = "\n".join(output_lines)
    result = re.sub(r"\n{3,}", "\n\n", result).strip()
    return result + "\n", removed


def has_broken_fragments(text: str) -> bool:
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", "|", "-", "*")):
            continue
        for sentence in _split_raw_sentences(stripped):
            words = WORD_RE.findall(prose_only(sentence))
            if not words:
                continue
            clean = re.sub(r"^\s*(?:\[[SL]\d+\]\s*)+", "", sentence)
            match = re.search(r"[A-Za-z]", clean)
            if match and match.group(0).islower():
                return True
            if len(words) <= 3 and citation_ids(sentence):
                return True
    return False


def citation_ids(text: str) -> list[str]:
    return re.findall(r"\[([SL]\d+)\]", text or "")

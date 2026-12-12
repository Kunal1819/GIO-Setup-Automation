from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from . import config
from . import style_rules
from .llm import clean_llm_output, get_chat_model, invoke_text, resolve_model
from .researcher import ResearchBrief, build_research_brief


class WriterState(TypedDict, total=False):
    topic: str
    thesis: list[str]
    target_words: int
    model: str
    stub: bool
    allow_web: bool
    style_samples: str
    brief: Any
    outline: str
    title: str
    draft: str
    final_article: str
    editor_notes: list[str]
    report: dict[str, Any]
    started_at: str
    finished_at: str


FALLBACK_HEADINGS = (
    "The Policy Trigger",
    "Who Controls the Chokepoint",
    "The Numbers Behind the Squeeze",
    "Allies, Substitutes, and Timing",
    "Counter-argument and Risk",
    "Strategic Takeaway",
)

FALLBACK_BODIES = (
    "Open with the specific policy action, its legal instrument, and the date it took effect. Explain who gains and who absorbs the cost.",
    "Identify the permit, processing step, shipping route, or payment channel that actually constrains the outcome. Name the institution that controls it.",
    "Use only figures from the evidence packet. Compare announced capacity with delivered capacity and note the lead time.",
    "Test whether allied sourcing, substitution, or stockpiling can close the gap before the political deadline. Name the projects and their status.",
    "State the strongest objection to the thesis. Weigh the evidence for faster adaptation, policy reversal, or market workarounds.",
    "End on the variable a reader should watch next. Tie it to a named actor, date, or observable data release. No summary list.",
)

BANNED_LIST_TEXT = ", ".join(style_rules.BANNED_TERMS) + (
    ', and all "not just X, but Y" sentence templates'
)


def load_style_samples() -> str:
    if not config.STYLE_SAMPLES_DIR.exists():
        return ""
    files = sorted(
        path
        for path in config.STYLE_SAMPLES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt"}
    )
    parts: list[str] = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL).strip()
        if text:
            parts.append(f"--- STYLE SAMPLE: {path.name} ---\n{text}")
    if not parts:
        return ""
    return "\n\n".join(parts)[: config.STYLE_SAMPLE_CHAR_LIMIT]


def _has_required_structure(text: str) -> bool:
    headings = [
        heading.strip().lower()
        for heading in re.findall(r"(?m)^##\s+(.+?)\s*$", text or "")
    ]
    if len(headings) < 4:
        return False
    has_counter = any("counter" in heading or "risk" in heading for heading in headings)
    has_takeaway = any(
        "takeaway" in heading or "bottom line" in heading for heading in headings
    )
    return has_counter and has_takeaway


def extract_title(outline: str, topic: str) -> str:
    match = re.search(r"(?m)^#\s+(.+?)\s*$", outline or "")
    title = match.group(1).strip() if match else topic.strip()
    title = re.sub(
        r"^(?:title|working title)\s*[:.-]\s*", "", title, flags=re.IGNORECASE
    )
    return title.rstrip(" .,:;") or topic.strip()


def split_outline_sections(outline: str) -> list[dict[str, str]]:
    matches = list(re.finditer(r"(?m)^##\s+(.+?)\s*$", outline or ""))
    sections: list[dict[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(outline)
        sections.append(
            {
                "heading": match.group(1).strip(),
                "body": outline[start:end].strip(),
            }
        )
    return sections


def _display_heading(heading: str) -> str:
    cleaned = re.sub(
        r"^(?:section|part)\s+\d+\s*[:.\-]\s*",
        "",
        heading.strip(),
        flags=re.IGNORECASE,
    )
    return cleaned or heading.strip()


def _fallback_sections() -> list[dict[str, str]]:
    return [
        {"heading": heading, "body": body}
        for heading, body in zip(FALLBACK_HEADINGS, FALLBACK_BODIES)
    ]


def _ensure_structure(sections: list[dict[str, str]]) -> list[dict[str, str]]:
    if len(sections) < 3:
        return _fallback_sections()
    headings = [section["heading"].lower() for section in sections]
    if not any("counter" in heading or "risk" in heading for heading in headings):
        sections.append(
            {
                "heading": "Counter-argument and Risk",
                "body": FALLBACK_BODIES[4],
            }
        )
    if not any(
        "takeaway" in heading or "bottom line" in heading
        for heading in headings
    ):
        sections.append(
            {
                "heading": "Strategic Takeaway",
                "body": FALLBACK_BODIES[5],
            }
        )
    return sections[:8]


def _fallback_outline(topic: str, thesis_points: list[str]) -> str:
    thesis = " ".join(
        point.strip().rstrip(".") + "." for point in thesis_points if point.strip()
    ) or "The policy contest is really a contest over who can keep industrial capacity running."
    lines = [f"# {topic}", f"Thesis: {thesis}", ""]
    for heading, body in zip(FALLBACK_HEADINGS, FALLBACK_BODIES):
        lines.append(f"## {heading}")
        lines.append(f"- Claim: {body}")
        lines.append("- Evidence: Use only dated facts from the evidence packet.")
        lines.append("- Counterpoint: State the strongest objection before answering it.")
        lines.append("")
    return "\n".join(lines).strip()


def _allocate_words(count: int, total: int) -> list[int]:
    if count <= 0:
        return []
    if count >= 3:
        weights = [1.0] * (count - 2) + [0.85, 0.8]
    else:
        weights = [1.0] * count
    weight_sum = sum(weights)
    return [max(110, int(total * weight / weight_sum)) for weight in weights]


def _clean_section_body(text: str, heading: str) -> str:
    value = clean_llm_output(text)
    value = re.sub(r"^#{1,6}\s+.*?\n+", "", value, count=1)
    escaped = re.escape(heading)
    value = re.sub(
        rf"^(?:section\s+\d+\s*[:.-]\s*)?{escaped}\s*\n+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"^section\s+\d+\s*[:.-]\s*", "", value, flags=re.IGNORECASE)
    return value.strip()


def _normalize_article(text: str, title: str) -> str:
    value = clean_llm_output(text)
    value = re.sub(
        r"^(?:sure|certainly|here(?:'s| is)[^\n]*)\s*\n+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    if not value.lstrip().startswith("#"):
        value = f"# {title}\n\n{value.lstrip()}"
    value = re.sub(r"\n{3,}", "\n\n", value).strip()
    return value + "\n"


def _valid_citation_ids(brief: ResearchBrief) -> set[str]:
    valid = {source.id for source in brief.web_sources if source.id}
    valid.update(chunk.id for chunk in brief.local_chunks if chunk.id)
    return valid


def _remove_invalid_citations(
    text: str, valid: set[str]
) -> tuple[str, list[str]]:
    found = set(style_rules.citation_ids(text))
    invalid = sorted(found - valid)
    for citation in invalid:
        text = re.sub(rf"\[{re.escape(citation)}\]", "", text)
    return text, invalid


def _unsupported_summary(claims: list[dict[str, str]]) -> str:
    if not claims:
        return "none"
    values: list[str] = []
    for claim in claims[:20]:
        values.append(f"{claim.get('value', '')} (normalized {claim.get('core', '')})")
    return "; ".join(values)


def _flagged_terms(hits: list[style_rules.BannedHit]) -> str:
    return "; ".join(f"{hit.term} x{hit.count}" for hit in hits)


def build_graph(
    model: str,
    stub: bool,
    allow_web: bool,
    on_event: Callable[[str, str], None] | None = None,
) -> Any:
    def emit(event: str, node: str) -> None:
        if on_event:
            on_event(event, node)

    def research_node(state: WriterState) -> dict[str, Any]:
        emit("start", "research")
        brief = build_research_brief(
            state["topic"],
            state.get("thesis", []),
            stub=stub,
            allow_web=allow_web,
            top_k=config.DEFAULT_TOP_K,
            model=model,
        )
        emit("done", "research")
        return {"brief": brief}

    def outline_node(state: WriterState) -> dict[str, Any]:
        emit("start", "outline")
        brief: ResearchBrief = state["brief"]
        thesis_block = "\n".join(
            f"- {point}" for point in state.get("thesis", [])
        ) or "- No explicit thesis supplied"
        system = (
            "You are the planning editor for a long-form geopolitical-economics publication. "
            "Build an evidence-first outline that a skeptical reader could audit.\n"
            "Required structure: one H1 title; a 'Thesis:' line; exactly four analytical H2 sections, "
            "each with 'Claim', 'Evidence', and 'Counterpoint' bullets; then '## Counter-argument and Risk'; "
            "then '## Strategic Takeaway'.\n"
            "Use only facts in the evidence packet and the author's thesis bullets. "
            "Make each of the four analytical sections cover a distinct mechanism, not a restatement of the thesis. "
            "Do not reuse a thesis bullet verbatim as a heading. Assign each key statistic to one section only. "
            "When evidence is thin, keep the claim analytical and say what is unproven.\n"
            f"Never use these banned words or templates: {BANNED_LIST_TEXT}.\n"
            "Return markdown only. No preamble."
        )
        user = (
            "[[TASK:OUTLINE]]\n"
            f"TOPIC: {state['topic']}\n"
            f"THESIS BULLETS:\n{thesis_block}\n"
            f"TARGET_WORDS: {state.get('target_words', config.DEFAULT_WORDS)}\n"
            "EVIDENCE PACKET:\n"
            + brief.context_for_prompt(config.OUTLINE_EVIDENCE_CHARS)
        )
        llm = get_chat_model(
            model=model,
            temperature=0.45,
            num_predict=1600,
            stub=stub,
        )
        outline = invoke_text(llm, system, user)
        if not outline:
            outline = _fallback_outline(state["topic"], state.get("thesis", []))
        if len(split_outline_sections(outline)) < 2:
            outline = _fallback_outline(state["topic"], state.get("thesis", []))
        title = extract_title(outline, state["topic"])
        emit("done", "outline")
        return {"outline": outline, "title": title}

    def draft_node(state: WriterState) -> dict[str, Any]:
        emit("start", "draft")
        brief: ResearchBrief = state["brief"]
        outline = state["outline"]
        title = state.get("title") or extract_title(outline, state["topic"])
        sections = _ensure_structure(split_outline_sections(outline))
        budgets = _allocate_words(len(sections), state.get("target_words", config.DEFAULT_WORDS))
        style_samples = state.get("style_samples", "")
        if style_samples:
            anchor_text = style_samples
        else:
            anchor_text = "No style samples found. Follow the cadence rules exactly."
        system = (
            "You are drafting a long-form geopolitical-economics article in a specific author's voice. "
            "Match the author's cadence, transitions, and analytical temperament without copying distinctive phrases.\n"
            f"STYLE ANCHORS:\n{anchor_text}\n\n"
            f"GLOBAL RULES:\n{style_rules.STYLE_GUIDE}\n\n"
            "Never repeat a fact, statistic, example, or closing line that appeared in an earlier section. "
            "Each section must advance a new inference.\n"
            "Return only the requested section body as prose. No headings, no bullet lists, no meta commentary. "
            "Attach the exact [S#] or [L#] citation from the evidence packet to every factual claim. "
            "Include at least one citation marker in this section. Do not add a Sources section."
        )
        parts = [f"# {title}"]
        previous_tail = ""
        thesis_block = "\n".join(
            f"- {point}" for point in state.get("thesis", [])
        )
        for index, section in enumerate(sections):
            heading = _display_heading(section["heading"])
            budget = budgets[index]
            user = (
                "[[TASK:SECTION]]\n"
                f"TOPIC: {state['topic']}\n"
                f"SECTION_NUMBER: {index + 1} of {len(sections)}\n"
                f"SECTION_HEADING: {heading}\n"
                f"SECTION_WORDS: {budget}\n"
                f"SECTION_BRIEF:\n{section['body']}\n\n"
                f"AUTHOR THESIS:\n{thesis_block or '- No explicit thesis supplied'}\n\n"
                f"FULL OUTLINE:\n{outline[:2600]}\n\n"
                "EVIDENCE PACKET:\n"
                + brief.context_for_prompt(config.DRAFT_EVIDENCE_CHARS)
                + f"\n\nPREVIOUS_SECTION_ENDING:\n{previous_tail or '(start of article)'}\n\n"
                "Write only this section's body. Vary sentence length sharply. Use active voice. "
                "Include at least one sentence of 8 words or fewer and at least one of 22 words or more. "
                "Include at least one exact [S#] or [L#] citation from the evidence packet in this section. "
                "Every number, percentage, currency amount, or date must be supported by the evidence packet. "
                f"Use about {budget} words. Never use these banned terms: {BANNED_LIST_TEXT}."
            )
            llm = get_chat_model(
                model=model,
                temperature=0.75,
                num_predict=min(1500, max(450, int(budget * 2.4))),
                stub=stub,
            )
            body = _clean_section_body(invoke_text(llm, system, user), heading)
            if not body:
                raise RuntimeError(f"Drafting returned an empty body for section: {heading}")
            parts.append(f"## {heading}")
            parts.append(body)
            previous_tail = body[-700:]
        draft = "\n\n".join(parts).strip() + "\n"
        emit("done", "draft")
        return {"draft": draft, "title": title}

    def editor_node(state: WriterState) -> dict[str, Any]:
        emit("start", "editor")
        brief: ResearchBrief = state["brief"]
        draft = state["draft"]
        title = state.get("title") or extract_title(state.get("outline", ""), state["topic"])
        target = state.get("target_words", config.DEFAULT_WORDS)
        style_samples = state.get("style_samples", "")
        evidence = brief.evidence_text()
        valid_ids = _valid_citation_ids(brief)
        notes: list[str] = []
        before = style_rules.analyze_text(draft)
        unsupported_before = style_rules.unsupported_numeric_claims(draft, evidence)
        article, invalid_before = _remove_invalid_citations(draft, valid_ids)
        if invalid_before:
            notes.append(
                "Removed citation IDs not present in the brief: "
                + ", ".join(invalid_before)
            )
        if not style_samples:
            notes.append(
                "No style samples were found; voice matching used the global cadence rules only."
            )
        anchor_block = style_samples[: config.EDITOR_STYLE_CHARS] or "No style anchors available."
        editor_system = (
            "You are an adversarial human line editor working for an independent geopolitical-economics writer. "
            "Your job is to make the prose sound written by a person with a point of view, not assembled by a model.\n\n"
            "EDITING RULES\n"
            "1. Burstiness: break uniform cadence. Alternate 5-8 word assertions with 22-32 word multi-clause analytical sentences. "
            "No three consecutive sentences of similar length.\n"
            "2. Active voice. Name actors, institutions, dates, figures, and physical chokepoints when the evidence supports them.\n"
            "3. Delete every banned term and every symmetrical 'not just X, but Y' construction.\n"
            "4. No bullet lists and no tidy three-point section endings. Prose only apart from the H1 title and H2 headings.\n"
            "5. Verify every numeral, percentage, currency amount, and date against the evidence packet. Delete unsupported figures "
            "instead of guessing. Never add a new fact, quote, event, or citation.\n"
            "6. Preserve every valid [S#] and [L#] citation that is attached to a surviving claim. Remove citations that no longer fit.\n"
            "7. Keep the argument and structure. Keep the length within roughly 10 percent of the draft.\n"
            "8. Do not append a Sources section. Do not explain your edits. Return only the final article, beginning with the H1 title.\n"
            "9. Remove repetition: any statistic, example, or closing line should appear once. Cut restatements of earlier sections.\n"
            "10. Preserve at least one valid citation in each factual section; never invent a citation.\n"
            "11. Make substantive cuts and transitions. Do not return a near-copy of the draft.\n"
            "12. Cadence check: keep at least six sentences of 8 words or fewer across the article, "
            "including one short assertion or fragment per section. Keep at least one 22+ word analytical sentence per section.\n"
            f"BANNED TERMS: {BANNED_LIST_TEXT}.\n\n"
            f"STYLE ANCHORS:\n{anchor_block}"
        )
        unsupported_text = _unsupported_summary(unsupported_before)
        user = (
            "[[TASK:EDIT]]\n"
            f"TITLE: {title}\n"
            f"TARGET_WORDS: {target}\n"
            f"DRAFT_WORDS: {style_rules.word_count(draft)}\n"
            f"UNSUPPORTED_NUMBERS_TO_FIX: {unsupported_text}\n\n"
            "EVIDENCE PACKET:\n"
            + brief.context_for_prompt(config.EDITOR_EVIDENCE_CHARS)
            + "\n\n<<<ARTICLE>>>\n"
            + article
            + "\n<<<END_ARTICLE>>>"
        )
        editor_llm = get_chat_model(
            model=model,
            temperature=0.65,
            num_predict=min(5200, int(target * 3.0) + 600),
            stub=stub,
        )
        edited = _normalize_article(invoke_text(editor_llm, editor_system, user), title)
        if style_rules.word_count(edited) < max(250, int(target * 0.4)):
            notes.append(
                "Editor output was too short; kept the original draft and applied deterministic cleanup."
            )
            edited = draft
        elif style_rules.has_broken_fragments(edited):
            notes.append(
                "Editor output contained broken sentence fragments; kept the original draft and applied deterministic cleanup."
            )
            edited = draft
        elif not _has_required_structure(edited):
            notes.append(
                "Editor output lost the required H2 structure; kept the original draft and applied deterministic cleanup."
            )
            edited = draft
        article, invalid_after = _remove_invalid_citations(edited, valid_ids)
        if invalid_after:
            notes.append(
                "Removed citation IDs the editor invented: " + ", ".join(invalid_after)
            )

        numeric_attempts = 0
        unsupported = style_rules.unsupported_numeric_claims(article, evidence)
        while unsupported and numeric_attempts < 1:
            numeric_attempts += 1
            repair_user = (
                "[[TASK:EDIT]]\n"
                "Revise the article below by removing or correcting every figure that cannot be matched to the evidence packet. "
                "Delete the unsupported claim when no supported replacement exists. Do not invent a replacement. "
                "Keep all structure, valid citations, and prose cadence. Return only the full article.\n\n"
                f"UNSUPPORTED_FIGURES: {_unsupported_summary(unsupported)}\n\n"
                "EVIDENCE PACKET:\n"
                + brief.context_for_prompt(config.EDITOR_EVIDENCE_CHARS)
                + "\n\n<<<ARTICLE>>>\n"
                + article
                + "\n<<<END_ARTICLE>>>"
            )
            repaired = invoke_text(editor_llm, editor_system, repair_user)
            article = _normalize_article(repaired, title)
            article, invalid_retry = _remove_invalid_citations(article, valid_ids)
            if invalid_retry:
                notes.append(
                    "Removed citation IDs during numeric repair: "
                    + ", ".join(invalid_retry)
                )
            unsupported = style_rules.unsupported_numeric_claims(article, evidence)

        banned_attempts = 0
        hits = style_rules.find_banned(article)
        while hits and banned_attempts < 2:
            banned_attempts += 1
            flagged = _flagged_terms(hits)
            banned_user = (
                "[[TASK:EDIT]]\n"
                "Rewrite the article to eliminate every listed banned term or sentence template. "
                "Replace a bland adjective with a concrete detail, or cut the sentence. Preserve all facts, "
                "numbers that are supported by the packet, citations, headings, and overall structure. "
                "Return only the full article.\n\n"
                f"BANNED_FOUND: {flagged}\n\n"
                "EVIDENCE PACKET:\n"
                + brief.context_for_prompt(config.EDITOR_EVIDENCE_CHARS)
                + "\n\n<<<ARTICLE>>>\n"
                + article
                + "\n<<<END_ARTICLE>>>"
            )
            banned_llm = get_chat_model(
                model=model,
                temperature=0.45,
                num_predict=min(5200, int(target * 3.0) + 600),
                stub=stub,
            )
            rewritten = invoke_text(banned_llm, editor_system, banned_user)
            article = _normalize_article(rewritten, title)
            article, invalid_banned = _remove_invalid_citations(article, valid_ids)
            if invalid_banned:
                notes.append(
                    "Removed citation IDs during banned-term rewrite: "
                    + ", ".join(invalid_banned)
                )
            hits = style_rules.find_banned(article)

        article = style_rules.sanitize_discourse_markers(article)
        unsupported = style_rules.unsupported_numeric_claims(article, evidence)
        removed_sentences: list[str] = []
        if unsupported:
            article, removed_sentences = style_rules.remove_claims_from_text(
                article, [claim["core"] for claim in unsupported]
            )
            notes.append(
                "Removed sentences containing figures with no support in the brief: "
                + _unsupported_summary(unsupported)
            )
        article = _normalize_article(article, title)
        article, invalid_final = _remove_invalid_citations(article, valid_ids)
        if invalid_final:
            notes.append(
                "Removed invalid citations at final cleanup: " + ", ".join(invalid_final)
            )
        article = style_rules.sanitize_discourse_markers(article)
        article, duplicate_sentences = style_rules.remove_duplicate_sentences(article)
        if duplicate_sentences:
            notes.append(
                f"Removed {len(duplicate_sentences)} repeated sentence(s): "
                + "; ".join(duplicate_sentences[:5])
            )
        article = _normalize_article(article, title)

        after = style_rules.analyze_text(article)
        remaining_unsupported = style_rules.unsupported_numeric_claims(article, evidence)
        remaining_hits = style_rules.find_banned(article)
        if remaining_hits:
            notes.append(
                "Banned terms still present after cleanup: " + _flagged_terms(remaining_hits)
            )
        if remaining_unsupported:
            notes.append(
                "Figures still unmatched after cleanup: "
                + _unsupported_summary(remaining_unsupported)
            )
        report = {
            "metrics": after.to_dict(),
            "before_metrics": before.to_dict(),
            "unsupported_before": unsupported_before,
            "unsupported_removed": removed_sentences,
            "duplicate_sentences_removed": duplicate_sentences,
            "unsupported_remaining": remaining_unsupported,
            "banned_remaining": [
                {"term": hit.term, "count": hit.count} for hit in remaining_hits
            ],
            "invalid_citations_removed": sorted(
                set(invalid_before) | set(invalid_after) | set(invalid_final)
            ),
            "numeric_attempts": numeric_attempts,
            "banned_attempts": banned_attempts,
            "style_sample_chars": len(style_samples),
            "evidence_chars": len(evidence),
            "final_word_count": style_rules.word_count(article),
            "target_words": target,
        }
        emit("done", "editor")
        return {
            "final_article": article,
            "editor_notes": notes,
            "report": report,
            "title": title,
        }

    workflow = StateGraph(WriterState)
    workflow.add_node("research", research_node)
    workflow.add_node("outline", outline_node)
    workflow.add_node("draft", draft_node)
    workflow.add_node("editor", editor_node)
    workflow.add_edge(START, "research")
    workflow.add_edge("research", "outline")
    workflow.add_edge("outline", "draft")
    workflow.add_edge("draft", "editor")
    workflow.add_edge("editor", END)
    return workflow.compile()


def run_pipeline(
    topic: str,
    thesis_points: list[str],
    target_words: int = config.DEFAULT_WORDS,
    model: str | None = None,
    stub: bool = False,
    allow_web: bool = True,
    on_event: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    config.ensure_dirs()
    chosen = model or config.PRIMARY_MODEL
    if not stub:
        chosen, _ = resolve_model(chosen)
    initial: WriterState = {
        "topic": topic.strip(),
        "thesis": [point.strip() for point in thesis_points if point.strip()],
        "target_words": target_words,
        "model": chosen,
        "stub": stub,
        "allow_web": allow_web,
        "style_samples": load_style_samples(),
        "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    graph = build_graph(
        model=chosen,
        stub=stub,
        allow_web=allow_web,
        on_event=on_event,
    )
    final_state: dict[str, Any] = dict(initial)
    for update in graph.stream(initial, stream_mode="updates"):
        for _, partial in (update or {}).items():
            if partial:
                final_state.update(partial)
    final_state["finished_at"] = datetime.now(timezone.utc).isoformat(
        timespec="seconds"
    )
    final_state["chosen_model"] = chosen
    return final_state

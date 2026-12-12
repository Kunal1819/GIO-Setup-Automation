from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

from rich.console import Console
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table

from src import config, style_rules
from src.graph import load_style_samples, run_pipeline
from src.ingest import ingest_all
from src.llm import (
    OllamaUnavailable,
    ensure_embed_model,
    get_chat_model,
    invoke_text,
    resolve_model,
)

console = Console()
APP_EVENT_PREFIX = "@@GIO_EVENT@@ "


NODE_LABELS = {
    "research": "Researching: web search + local RAG",
    "outline": "Building claim-evidence-counterargument outline",
    "draft": "Drafting section by section",
    "editor": "Humanizing, style-checking, fact-checking",
}


def _app_event(payload: dict[str, object]) -> None:
    try:
        print(
            APP_EVENT_PREFIX
            + json.dumps(payload, ensure_ascii=False, default=str),
            flush=True,
        )
    except Exception:
        pass


def _slugify(topic: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", topic.lower()).strip("-")
    return slug[:60].strip("-") or "article"


def _parse_thesis(raw: str | None) -> list[str]:
    if not raw:
        return []
    parts = re.split(r"(?:\s*\|\|\s*|[;\n]+)", raw)
    return [part.strip() for part in parts if part.strip()]


def _prompt_thesis() -> list[str]:
    bullets: list[str] = []
    for index in range(3):
        required = index < 2
        label = f"Thesis bullet {index + 1}" + ("" if required else " (optional)")
        while True:
            value = Prompt.ask(f"[bold]{label}[/bold]").strip()
            if value:
                bullets.append(value)
                break
            if required:
                console.print(
                    "[yellow]Enter at least two thesis bullets so the outline has an angle.[/yellow]"
                )
            else:
                break
    return bullets


def _node_callback(status: object) -> object:
    def callback(event: str, node: str) -> None:
        label = NODE_LABELS.get(node, node)
        if event == "start":
            status.update(f"[bold cyan]{label}...[/bold cyan]")
        elif event == "done":
            status.update(f"[green]Finished:[/green] {label}")

    return callback


def _count_style_samples() -> int:
    if not config.STYLE_SAMPLES_DIR.exists():
        return 0
    return sum(
        1
        for path in config.STYLE_SAMPLES_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".txt"}
    )


def _banned_count(metrics: dict[str, object]) -> int:
    hits = metrics.get("banned_hits", [])
    if not isinstance(hits, list):
        return 0
    return sum(int(hit.get("count", 0)) for hit in hits if isinstance(hit, dict))


def _fmt(value: object) -> str:
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def _merge_metrics(before: dict[str, object], after: dict[str, object]) -> Table:
    table = Table(title="Style and fact-check report", header_style="bold cyan")
    table.add_column("Metric")
    table.add_column("Before", justify="right")
    table.add_column("After", justify="right")
    rows = [
        ("Words", "word_count"),
        ("Sentences", "sentence_count"),
        ("Mean sentence length", "mean_sentence_length"),
        ("Sentence length std dev", "sentence_std"),
        ("Burstiness (std / mean)", "burstiness"),
        ("Short sentences <= 8 words (%)", "short_sentence_pct"),
        ("Long sentences >= 22 words (%)", "long_sentence_pct"),
        ("Lexical diversity (TTR)", "ttr"),
    ]
    for label, key in rows:
        table.add_row(label, _fmt(before.get(key, "")), _fmt(after.get(key, "")))
    table.add_row(
        "Banned term hits",
        str(_banned_count(before)),
        str(_banned_count(after)),
    )
    table.add_row(
        "Bullet-ending sections",
        str(before.get("bullet_section_count", "")),
        str(after.get("bullet_section_count", "")),
    )
    return table


def _critique_markdown(state: dict[str, object]) -> str:
    brief = state["brief"]
    report = state.get("report", {}) or {}
    before = report.get("before_metrics", {}) or {}
    after = report.get("metrics", {}) or {}
    title = str(state.get("title", "Untitled"))
    lines: list[str] = [
        f"# Structural Critique: {title}",
        "",
        f"- Generated: {state.get('finished_at', '')}",
        f"- Model: {state.get('chosen_model', '')}",
        f"- Mode: {'stub (plumbing test)' if state.get('stub') else 'local Ollama'}",
        f"- Web research: {'enabled' if state.get('allow_web') else 'disabled'}",
        f"- Target words: {state.get('target_words', '')}",
        f"- Final words: {report.get('final_word_count', '')}",
        f"- Evidence characters: {report.get('evidence_chars', '')}",
        f"- Style sample characters: {report.get('style_sample_chars', '')}",
        "",
        "## Style metrics",
        "",
        "| Metric | Before edit | After edit |",
        "|---|---:|---:|",
    ]
    rows = [
        ("Words", "word_count"),
        ("Sentences", "sentence_count"),
        ("Mean sentence length", "mean_sentence_length"),
        ("Sentence length std dev", "sentence_std"),
        ("Burstiness (std / mean)", "burstiness"),
        ("Short sentences <= 8 words (%)", "short_sentence_pct"),
        ("Long sentences >= 22 words (%)", "long_sentence_pct"),
        ("Lexical diversity (TTR)", "ttr"),
        ("Bullet-ending sections", "bullet_section_count"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | {_fmt(before.get(key, ''))} | {_fmt(after.get(key, ''))} |")
    lines.append(
        f"| Banned term hits | {_banned_count(before)} | {_banned_count(after)} |"
    )
    lines.extend(["", "## Fact-check ledger", ""])
    unsupported_before = report.get("unsupported_before", []) or []
    unsupported_after = report.get("unsupported_remaining", []) or []
    lines.append("### Unsupported or unmatched figures before editing")
    lines.append("")
    if unsupported_before:
        for claim in unsupported_before:
            lines.append(
                f"- `{claim.get('value', '')}` (normalized `{claim.get('core', '')}`): {claim.get('context', '')}"
            )
    else:
        lines.append("- None detected.")
    lines.append("")
    lines.append("### Sentences removed for unsupported figures")
    lines.append("")
    removed = report.get("unsupported_removed", []) or []
    if removed:
        for sentence in removed:
            lines.append(f"- {sentence}")
    else:
        lines.append("- None removed by the deterministic fallback.")
    lines.append("")
    lines.append("### Repeated sentences removed")
    lines.append("")
    duplicate_sentences = report.get("duplicate_sentences_removed", []) or []
    if duplicate_sentences:
        for sentence in duplicate_sentences:
            lines.append(f"- {sentence}")
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("### Remaining unmatched figures")
    lines.append("")
    if unsupported_after:
        for claim in unsupported_after:
            lines.append(
                f"- `{claim.get('value', '')}` (normalized `{claim.get('core', '')}`): {claim.get('context', '')}"
            )
    else:
        lines.append("- None.")
    lines.append("")
    lines.append("### Citation hygiene")
    lines.append("")
    invalid = report.get("invalid_citations_removed", []) or []
    lines.append(
        "- Invalid citation IDs removed: "
        + (", ".join(invalid) if invalid else "none")
    )
    lines.append("")
    lines.append("### Banned terms remaining")
    lines.append("")
    remaining_banned = report.get("banned_remaining", []) or []
    if remaining_banned:
        for hit in remaining_banned:
            lines.append(f"- {hit.get('term')}: {hit.get('count')}")
    else:
        lines.append("- None.")
    lines.extend(["", "## Editor notes", ""])
    notes = state.get("editor_notes", []) or []
    if notes:
        lines.extend(f"- {note}" for note in notes)
    else:
        lines.append("- No additional editorial interventions were needed.")
    lines.extend(["", "## Outline", "", str(state.get("outline", ""))])
    lines.extend(["", "## Research queries", ""])
    queries = getattr(brief, "queries", []) or []
    if queries:
        lines.extend(f"- {query}" for query in queries)
    else:
        lines.append("- None.")
    lines.extend(["", "## Web sources", ""])
    web_sources = getattr(brief, "web_sources", []) or []
    if web_sources:
        for source in web_sources:
            lines.append(
                f"- [{source.id}] [{source.title}]({source.url}) - {source.extraction}; "
                f"accessed {source.fetched_at[:10]}; query: {source.query}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Local evidence", ""])
    local_chunks = getattr(brief, "local_chunks", []) or []
    if local_chunks:
        for chunk in local_chunks:
            lines.append(
                f"- [{chunk.id}] {chunk.source} - {chunk.section}; score {chunk.score}; "
                f"indexed {chunk.ingested_at}"
            )
    else:
        lines.append("- None.")
    lines.extend(["", "## Research notes", ""])
    research_notes = getattr(brief, "notes", []) or []
    if research_notes:
        lines.extend(f"- {note}" for note in research_notes)
    else:
        lines.append("- None.")
    lines.extend(
        [
            "",
            "## Method note",
            "",
            "Burstiness is the population standard deviation of sentence lengths divided by the mean. "
            "TTR is the raw type-token ratio of alphabetic tokens in prose. These are local heuristics, "
            "not guarantees about any third-party detector.",
            "",
        ]
    )
    return "\n".join(lines)


def _unique_path(base: Path) -> Path:
    if not base.exists():
        return base
    stem = base.stem
    suffix = base.suffix
    parent = base.parent
    counter = 2
    while True:
        candidate = parent / f"{stem}-{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _write_outputs(
    state: dict[str, object], article: str
) -> tuple[Path, Path]:
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = _slugify(str(state.get("topic", "article")))
    article_path = _unique_path(config.OUTPUT_DIR / f"{timestamp}-{slug}.md")
    critique_path = _unique_path(config.OUTPUT_DIR / f"{timestamp}-{slug}-critique.md")
    article_path.write_text(article, encoding="utf-8")
    critique_path.write_text(_critique_markdown(state), encoding="utf-8")
    return article_path, critique_path


def cmd_ingest(args: argparse.Namespace) -> int:
    config.ensure_dirs()
    app_events = bool(getattr(args, "app_events", False))
    if app_events:
        _app_event(
            {
                "type": "started",
                "command": "ingest",
                "reset": bool(args.reset),
            }
        )
    if not args.stub:
        try:
            ensure_embed_model()
        except OllamaUnavailable as exc:
            console.print(
                Panel(
                    str(exc)
                    + "\n\nStart Ollama and run: ollama pull nomic-embed-text",
                    title="Embedding model required",
                    style="red",
                )
            )
            if app_events:
                _app_event(
                    {
                        "type": "error",
                        "command": "ingest",
                        "message": str(exc),
                    }
                )
            return 1

    def progress(source: str, status: str) -> None:
        if app_events:
            _app_event(
                {
                    "type": "file",
                    "command": "ingest",
                    "source": source,
                    "status": status,
                }
            )

    description = "Indexing data/sources into ChromaDB"
    if args.stub:
        description += " with stub embeddings (plumbing test)"
    with console.status(f"[bold cyan]{description}...[/bold cyan]", spinner="dots"):
        report = ingest_all(
            reset=args.reset,
            stub=args.stub,
            progress=progress if app_events else None,
        )
    if args.stub:
        console.print(
            Panel(
                "STUB EMBEDDINGS were used. The index is test-only. "
                "Run 'python main.py ingest' without --stub for real nomic-embed-text vectors.",
                title="Stub mode",
                style="yellow",
            )
        )
    table = Table(title="Ingestion summary", header_style="bold cyan")
    table.add_column("Status")
    table.add_column("Source")
    table.add_column("Detail")
    for item in report.get("indexed", []):
        table.add_row("indexed", item.get("source", ""), f"{item.get('chunks', 0)} chunks")
    for item in report.get("skipped", []):
        table.add_row("skipped", item, "SHA-256 unchanged")
    for item in report.get("empty", []):
        table.add_row("empty", item, "no extractable text")
    for item in report.get("pruned", []):
        table.add_row("pruned", item, "removed from sources")
    for item in report.get("errors", []):
        table.add_row("error", item.get("source", ""), item.get("error", ""))
    if table.row_count:
        console.print(table)
    console.print(
        f"[bold]Files seen:[/bold] {report.get('files_seen', 0)}  "
        f"[bold]New chunks:[/bold] {report.get('chunks', 0)}"
    )
    errors = report.get("errors", [])
    if app_events:
        _app_event(
            {
                "type": "result",
                "command": "ingest",
                "summary": {
                    "filesSeen": report.get("files_seen", 0),
                    "chunks": report.get("chunks", 0),
                    "indexed": len(report.get("indexed", []) or []),
                    "skipped": len(report.get("skipped", []) or []),
                    "empty": len(report.get("empty", []) or []),
                    "pruned": len(report.get("pruned", []) or []),
                    "errors": [
                        str(item.get("error", "")) if isinstance(item, dict) else str(item)
                        for item in errors
                    ],
                },
            }
        )
    if errors:
        console.print(f"[yellow]{len(errors)} file(s) reported errors.[/yellow]")
        return 1
    return 0


def cmd_write(args: argparse.Namespace) -> int:
    config.ensure_dirs()
    app_events = bool(getattr(args, "app_events", False))
    interactive = not args.topic or not args.thesis
    topic = (args.topic or "").strip()
    if not topic:
        topic = Prompt.ask("[bold]Article topic[/bold]").strip()
    if not topic:
        console.print("[red]A topic is required.[/red]")
        if app_events:
            _app_event({"type": "error", "command": "write", "message": "A topic is required."})
        return 1
    thesis = _parse_thesis(args.thesis)
    if not thesis:
        thesis = _prompt_thesis()
    words = args.words
    if words is None:
        if interactive:
            raw_words = Prompt.ask(
                "[bold]Target word count[/bold]", default=str(config.DEFAULT_WORDS)
            )
            try:
                words = int(raw_words)
            except ValueError:
                words = config.DEFAULT_WORDS
        else:
            words = config.DEFAULT_WORDS
    if words < 300 or words > 5000:
        console.print("[red]Word target must be between 300 and 5000.[/red]")
        if app_events:
            _app_event(
                {
                    "type": "error",
                    "command": "write",
                    "message": "Word target must be between 300 and 5000.",
                }
            )
        return 1
    model = args.model or config.PRIMARY_MODEL
    if args.stub:
        chosen = model
        console.print(
            Panel(
                "STUB MODE: Ollama is not called and the text is plumbing only. "
                "Use this to verify the pipeline; run without --stub for real drafting.",
                title="Stub mode",
                style="yellow",
            )
        )
    else:
        try:
            chosen, available = resolve_model(model)
            if chosen != model:
                console.print(
                    f"[yellow]Model '{model}' is unavailable; using fallback '{chosen}'.[/yellow]"
                )
            ensure_embed_model()
        except OllamaUnavailable as exc:
            console.print(
                Panel(
                    str(exc)
                    + "\n\nStart Ollama, then run:\n"
                    f"  ollama pull {config.PRIMARY_MODEL}\n"
                    f"  ollama pull {config.EMBED_MODEL}",
                    title="Ollama required",
                    style="red",
                )
            )
            if app_events:
                _app_event(
                    {
                        "type": "error",
                        "command": "write",
                        "message": str(exc),
                    }
                )
            return 1
    style_count = _count_style_samples()
    summary = Table.grid(padding=(0, 2))
    summary.add_column(style="bold cyan")
    summary.add_column()
    summary.add_row("Topic", topic)
    summary.add_row("Thesis", "\n".join(f"- {point}" for point in thesis))
    summary.add_row("Words", str(words))
    summary.add_row("Model", chosen)
    summary.add_row("Web research", "disabled" if args.no_web else "enabled")
    summary.add_row("Style anchors", f"{style_count} file(s)")
    console.print(Panel(summary, title="Run plan", border_style="cyan"))
    if style_count == 0:
        console.print(
            "[yellow]No style samples found in data/style_samples; cadence matching will use the global rules only.[/yellow]"
        )
    if app_events:
        _app_event(
            {
                "type": "started",
                "command": "write",
                "topic": topic,
                "targetWords": words,
                "web": not args.no_web,
                "model": chosen,
            }
        )
    completed: list[str] = []
    try:
        with console.status("[bold cyan]Starting pipeline...[/bold cyan]", spinner="dots") as status:
            status_callback = _node_callback(status)

            def callback(event: str, node: str) -> None:
                status_callback(event, node)
                if app_events:
                    _app_event(
                        {
                            "type": "stage",
                            "command": "write",
                            "event": event,
                            "node": node,
                        }
                    )

            state = run_pipeline(
                topic=topic,
                thesis_points=thesis,
                target_words=words,
                model=chosen,
                stub=args.stub,
                allow_web=not args.no_web,
                on_event=callback,
            )
            completed = list(NODE_LABELS.keys())
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
        if app_events:
            _app_event(
                {"type": "error", "command": "write", "message": "Interrupted."}
            )
        return 130
    except Exception as exc:
        console.print(
            Panel(
                f"{type(exc).__name__}: {exc}\n\nRun with --debug for a traceback.",
                title="Pipeline failed",
                style="red",
            )
        )
        if app_events:
            _app_event(
                {
                    "type": "error",
                    "command": "write",
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        if getattr(args, "debug", False):
            console.print_exception(show_locals=False)
        return 1
    brief = state["brief"]
    final_article = str(state.get("final_article", "")).strip()
    if not final_article:
        console.print("[red]The editor returned an empty article.[/red]")
        if app_events:
            _app_event(
                {
                    "type": "error",
                    "command": "write",
                    "message": "The editor returned an empty article.",
                }
            )
        return 1
    article_body = re.split(r"(?m)^##\s+Sources\s*$", final_article, maxsplit=1)[0].rstrip()
    if not article_body.startswith("#"):
        title = str(state.get("title", topic))
        article_body = f"# {title}\n\n{article_body}"
    cited_ids = set(style_rules.citation_ids(article_body))
    citation_block = brief.citation_block(cited_ids or None)
    article = article_body + "\n\n" + citation_block
    if not article.endswith("\n"):
        article += "\n"
    article_path, critique_path = _write_outputs(state, article)
    report = state.get("report", {}) or {}
    before = report.get("before_metrics", {}) or {}
    after = report.get("metrics", {}) or {}
    console.print(_merge_metrics(before, after))
    cadence_warnings: list[str] = []
    try:
        if float(after.get("burstiness", 0) or 0) < 0.40:
            cadence_warnings.append("burstiness below 0.40")
        if float(after.get("short_sentence_pct", 0) or 0) < 8.0:
            cadence_warnings.append("fewer than 8% short sentences")
        if float(after.get("long_sentence_pct", 0) or 0) < 10.0:
            cadence_warnings.append("fewer than 10% long sentences")
        if float(after.get("long_sentence_pct", 0) or 0) > 35.0:
            cadence_warnings.append("more than 35% long sentences")
    except (TypeError, ValueError):
        cadence_warnings = []
    if cadence_warnings:
        console.print(
            "[yellow]Cadence warning: "
            + ", ".join(cadence_warnings)
            + ". Revise the draft or tighten the section prompts.[/yellow]"
        )
    remaining_banned = report.get("banned_remaining", []) or []
    remaining_unsupported = report.get("unsupported_remaining", []) or []
    if app_events:
        _app_event(
            {
                "type": "result",
                "command": "write",
                "articlePath": str(article_path),
                "critiquePath": str(critique_path),
                "targetWords": words,
                "wordCount": int(after.get("word_count", 0) or 0),
                "metrics": after,
                "warnings": cadence_warnings,
                "bannedRemaining": len(remaining_banned),
                "unmatchedRemaining": len(remaining_unsupported),
                "editorNotes": list(state.get("editor_notes", []) or [])[:6],
            }
        )
    result = Table.grid(padding=(0, 2))
    result.add_column(style="bold cyan")
    result.add_column()
    result.add_row("Completed stages", " -> ".join(completed))
    result.add_row("Banned hits remaining", str(len(remaining_banned)))
    result.add_row("Unmatched figures remaining", str(len(remaining_unsupported)))
    result.add_row("Article", str(article_path))
    result.add_row("Critique", str(critique_path))
    console.print(Panel(result, title="Output", border_style="green"))
    if remaining_banned or remaining_unsupported:
        console.print(
            "[yellow]Review the critique report: some flags survived the automatic passes.[/yellow]"
        )
    else:
        console.print(
            "[green]Clean pass: no banned terms or unmatched figures detected in the final draft.[/green]"
        )
    return 0


def _split_sources(text: str) -> tuple[str, str]:
    match = re.search(r"(?m)^##\s+Sources\s*$", text or "")
    if not match:
        return (text or "").strip(), ""
    return text[: match.start()].strip(), text[match.start() :].strip()


def _normalize_revision(text: str, title: str) -> str:
    value = text.strip()
    value = re.sub(
        r"^(?:sure|certainly|here(?:'s| is)[^\n]*)\s*\n+",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.split(r"(?m)^##\s+Sources\s*$", value, maxsplit=1)[0].strip()
    if not value.startswith("#"):
        value = f"# {title}\n\n{value}"
    return value.rstrip() + "\n"


def cmd_revise(args: argparse.Namespace) -> int:
    config.ensure_dirs()
    app_events = bool(getattr(args, "app_events", False))

    def fail(message: str) -> int:
        console.print(
            Panel(message, title="Revision failed", style="red")
        )
        if app_events:
            _app_event(
                {
                    "type": "error",
                    "command": "revise",
                    "message": message,
                }
            )
        return 1

    instruction = str(args.instruction or "").strip()
    if not instruction:
        return fail("A revision instruction is required.")

    try:
        article_path = Path(args.article).expanduser().resolve()
    except OSError:
        return fail("The article path is invalid.")
    output_root = config.OUTPUT_DIR.resolve()
    try:
        article_path.relative_to(output_root)
    except ValueError:
        return fail("Only articles inside the output folder can be revised.")
    if (
        not article_path.is_file()
        or article_path.suffix.lower() != ".md"
        or article_path.stem.endswith("-critique")
    ):
        return fail("Select a saved article Markdown file from the output folder.")

    try:
        raw = article_path.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return fail(f"Could not read the article: {exc}")
    body, sources_block = _split_sources(raw)
    if not body:
        return fail("The selected article is empty.")

    title_match = re.search(r"(?m)^#\s+(.+?)\s*$", body)
    title = title_match.group(1).strip() if title_match else article_path.stem
    before = style_rules.analyze_text(body)
    original_words = int(before.word_count or 0)
    model = args.model or config.PRIMARY_MODEL

    if app_events:
        _app_event(
            {
                "type": "started",
                "command": "revise",
                "sourceArticle": str(article_path),
                "model": model,
            }
        )

    valid_ids = set(style_rules.citation_ids(raw))
    style = load_style_samples()[: config.EDITOR_STYLE_CHARS]
    system = (
        "You are a careful senior editor revising a finished geopolitical analysis article. "
        "Apply the user's instruction precisely while preserving the article's facts, structure, "
        "and voice.\n"
        "Rules:\n"
        "- Return only the complete revised article in Markdown.\n"
        "- Keep the H1 title and the existing H2 sections unless the instruction explicitly asks "
        "to add, remove, or rename one.\n"
        "- Preserve the Counter-argument and Risk and Strategic Takeaway headings.\n"
        "- Never invent facts, figures, dates, names, quotations, or citation IDs.\n"
        "- Keep existing [S#] and [L#] citations attached to the claims they support.\n"
        "- Do not add a Sources section. The existing Sources block is preserved separately.\n"
        "- Do not use these words or templates: "
        + ", ".join(style_rules.BANNED_TERMS)
        + ".\n"
        "- Match the cadence of the style reference where possible.\n"
        "- If the instruction is ambiguous, prefer the smallest edit that satisfies it."
    )
    user = (
        "STYLE REFERENCE:\n"
        + (style or "(no style samples available)")
        + "\n\nREVISION INSTRUCTION:\n"
        + instruction
        + "\n\nCURRENT ARTICLE:\n<<<ARTICLE>>>\n"
        + body
        + "\n<<<END_ARTICLE>>>"
    )

    try:
        chosen, _ = resolve_model(model)
        num_predict = min(7000, max(2200, original_words * 3 + 800))
        llm = get_chat_model(
            model=chosen,
            temperature=0.35,
            num_predict=num_predict,
        )
        if app_events:
            _app_event(
                {
                    "type": "stage",
                    "command": "revise",
                    "event": "start",
                    "node": "revision",
                }
            )
        revised_raw = invoke_text(llm, system, user)
    except OllamaUnavailable as exc:
        return fail(str(exc))
    except Exception as exc:
        if getattr(args, "debug", False):
            console.print_exception(show_locals=False)
        return fail(f"{type(exc).__name__}: {exc}")

    revised_body = _normalize_revision(revised_raw, title)
    revised_words = style_rules.word_count(revised_body)
    if revised_words < max(250, int(original_words * 0.3)):
        return fail("The model returned a revision that was far too short to use.")

    original_h2 = len(re.findall(r"(?m)^##\s+", body))
    revised_h2 = len(re.findall(r"(?m)^##\s+", revised_body))
    if original_h2 >= 4 and revised_h2 < 4:
        return fail("The revision lost the required H2 section structure.")

    found_ids = set(style_rules.citation_ids(revised_body))
    invalid_ids = sorted(found_ids - valid_ids)
    for citation in invalid_ids:
        revised_body = re.sub(rf"\[{re.escape(citation)}\]", "", revised_body)

    unsupported = style_rules.unsupported_numeric_claims(revised_body, raw)
    removed_figures: list[str] = []
    if unsupported:
        revised_body, removed_figures = style_rules.remove_claims_from_text(
            revised_body, [claim["core"] for claim in unsupported]
        )
        revised_body = _normalize_revision(revised_body, title)

    revised_body = style_rules.sanitize_discourse_markers(revised_body)
    revised_body, duplicate_sentences = style_rules.remove_duplicate_sentences(
        revised_body
    )
    revised_body = _normalize_revision(revised_body, title)
    after = style_rules.analyze_text(revised_body)
    remaining_banned = style_rules.find_banned(revised_body)
    remaining_unsupported = style_rules.unsupported_numeric_claims(
        revised_body, raw
    )
    warnings: list[str] = []
    try:
        if float(after.burstiness) < 0.40:
            warnings.append("burstiness below 0.40")
        if float(after.short_sentence_pct) < 8.0:
            warnings.append("fewer than 8% short sentences")
        if float(after.long_sentence_pct) < 10.0:
            warnings.append("fewer than 10% long sentences")
        if float(after.long_sentence_pct) > 35.0:
            warnings.append("more than 35% long sentences")
    except (TypeError, ValueError):
        warnings = []
    if remaining_banned:
        warnings.append(
            "banned terms remain: " + ", ".join(hit.term for hit in remaining_banned)
        )
    if remaining_unsupported:
        warnings.append(f"{len(remaining_unsupported)} unmatched figure(s) remain")

    article = revised_body.rstrip()
    if sources_block:
        article += "\n\n" + sources_block.rstrip()
    article += "\n"
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    target = _unique_path(
        config.OUTPUT_DIR / f"{timestamp}-{_slugify(title)}-revised.md"
    )
    target.write_text(article, encoding="utf-8")

    if app_events:
        _app_event(
            {
                "type": "stage",
                "command": "revise",
                "event": "done",
                "node": "revision",
            }
        )
        _app_event(
            {
                "type": "result",
                "command": "revise",
                "articlePath": str(target),
                "sourceArticle": str(article_path),
                "model": chosen,
                "wordCount": int(after.word_count or 0),
                "removedFigures": removed_figures,
                "removedDuplicates": len(duplicate_sentences),
                "invalidCitationsRemoved": invalid_ids,
                "warnings": warnings,
            }
        )

    console.print(_merge_metrics(before.to_dict(), after.to_dict()))
    result = Table.grid(padding=(0, 2))
    result.add_column(style="bold cyan")
    result.add_column()
    result.add_row("Source article", str(article_path))
    result.add_row("Revised article", str(target))
    result.add_row("Model", chosen)
    console.print(Panel(result, title="Revision saved", border_style="green"))
    if warnings:
        console.print("[yellow]Warnings: " + "; ".join(warnings) + "[/yellow]")
    return 0


def _interactive(debug: bool = False) -> int:
    args = SimpleNamespace(
        topic=None,
        thesis=None,
        words=None,
        model=config.PRIMARY_MODEL,
        no_web=False,
        stub=False,
        app_events=False,
        debug=debug,
    )
    return cmd_write(args)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description="Local long-form geopolitical-economics writing pipeline",
    )
    parser.add_argument("--debug", action="store_true", help="show tracebacks")
    subparsers = parser.add_subparsers(dest="command")
    ingest_parser = subparsers.add_parser("ingest", help="index data/sources into ChromaDB")
    ingest_parser.add_argument(
        "--reset", action="store_true", help="drop the existing collection before indexing"
    )
    ingest_parser.add_argument(
        "--stub", action="store_true", help="use deterministic hash embeddings for plumbing tests"
    )
    ingest_parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)
    ingest_parser.add_argument(
        "--app-events", action="store_true", help=argparse.SUPPRESS
    )
    write_parser = subparsers.add_parser("write", help="research, outline, draft, and edit an article")
    write_parser.add_argument("--topic", help="article topic")
    write_parser.add_argument(
        "--thesis", help="2-3 thesis bullets separated by semicolons or newlines"
    )
    write_parser.add_argument(
        "--words", type=int, default=None, help=f"target word count (default {config.DEFAULT_WORDS})"
    )
    write_parser.add_argument(
        "--model", default=config.PRIMARY_MODEL, help="Ollama drafting model"
    )
    write_parser.add_argument(
        "--no-web", action="store_true", help="skip live DuckDuckGo research"
    )
    write_parser.add_argument(
        "--stub", action="store_true", help="run the pipeline without Ollama for plumbing tests"
    )
    write_parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)
    write_parser.add_argument(
        "--app-events", action="store_true", help=argparse.SUPPRESS
    )
    revise_parser = subparsers.add_parser(
        "revise", help="apply a chat instruction to a saved article"
    )
    revise_parser.add_argument("--article", required=True, help="saved article Markdown path")
    revise_parser.add_argument("--instruction", required=True, help="change to apply")
    revise_parser.add_argument(
        "--model", default=config.PRIMARY_MODEL, help="Ollama revision model"
    )
    revise_parser.add_argument("--debug", action="store_true", default=argparse.SUPPRESS)
    revise_parser.add_argument(
        "--app-events", action="store_true", help=argparse.SUPPRESS
    )
    return parser


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass
    parser = build_parser()
    args = parser.parse_args()
    debug = bool(getattr(args, "debug", False))
    try:
        if args.command is None:
            return _interactive(debug=debug)
        if args.command == "ingest":
            return cmd_ingest(args)
        if args.command == "write":
            return cmd_write(args)
        if args.command == "revise":
            return cmd_revise(args)
        parser.print_help()
        return 0
    except KeyboardInterrupt:
        console.print("\n[yellow]Interrupted.[/yellow]")
        if getattr(args, "app_events", False):
            _app_event(
                {
                    "type": "error",
                    "command": getattr(args, "command", ""),
                    "message": "Interrupted.",
                }
            )
        return 130
    except Exception as exc:
        console.print(f"[bold red]Error:[/bold red] {type(exc).__name__}: {exc}")
        if getattr(args, "app_events", False):
            _app_event(
                {
                    "type": "error",
                    "command": getattr(args, "command", ""),
                    "message": f"{type(exc).__name__}: {exc}",
                }
            )
        if debug:
            console.print_exception(show_locals=False)
        return 1


if __name__ == "__main__":
    sys.exit(main())

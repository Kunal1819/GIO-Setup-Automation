# AGENTS.md

## Project identity

This repository is a fully local geopolitical-economics writing pipeline for Windows. The canonical root is:

`D:\geopolitics-writer\geopolitics-writer`

Do not write project files, virtual environments, model blobs, or caches to C:. The user has limited space on C: and explicitly wants this project on D:.

## Non-negotiable constraints

- Windows-first. Keep `setup.ps1` working. `setup.sh` is parity only and is not the primary target.
- Zero paid APIs and zero cloud LLM calls. Use local Ollama at `http://localhost:11434`.
- Primary model `qwen3:8b`. Fallbacks: `gemma3:4b`, `llama3.1:8b`.
- Embeddings model `nomic-embed-text`.
- Vector store is ChromaDB persisted to `./chroma_db`.
- Web research uses DuckDuckGo through the maintained `ddgs` package, with a `duckduckgo_search` import fallback.
- Keep all user-facing output in `./output`.
- Never commit secrets. There should not be any.

## Environment

- Use the project virtual environment: `.\.venv\Scripts\python.exe`.
- Python 3.13 is validated. Do not silently move to Python 3.14.
- Ollama models live in `.ollama-models` through `OLLAMA_MODELS`.
- Paths are derived from `src/config.py`; avoid hard-coded absolute paths in code.

## Commands

```powershell
.\.venv\Scripts\python.exe main.py ingest
.\.venv\Scripts\python.exe main.py ingest --reset
.\.venv\Scripts\python.exe main.py write --topic "..." --thesis "bullet; bullet" --words 1400
.\.venv\Scripts\python.exe main.py write --topic "..." --thesis "..." --no-web
.\.venv\Scripts\python.exe main.py write --topic "..." --thesis "..." --stub --no-web
.\.venv\Scripts\python.exe main.py ingest --stub
```

## File map

- `main.py`: argparse CLI, Rich output, article and critique file writing.
- `src/config.py`: paths, models, context limits, telemetry flags.
- `src/llm.py`: Ollama checks, chat and embedding wrappers, Qwen thinking cleanup, deterministic stub chat and hash embeddings.
- `src/style_rules.py`: banned patterns, style prompt, metric analysis, deterministic cleanup, numeric claim extraction and removal.
- `src/ingest.py`: PDF/DOCX/Markdown/TXT parsing, section metadata, chunking, SHA-256 skip logic, Chroma upserts, stale pruning, index signature.
- `src/researcher.py`: query generation, DDGS search, trafilatura extraction, deduplication, local vector retrieval, ResearchBrief.
- `src/graph.py`: LangGraph state machine with research, outline, draft, editor nodes; prompts; numeric verification; citation repair.

## Pipeline invariants

- Four explicit LangGraph nodes and no silent cloud fallback.
- Every factual figure or date in a draft must be traceable to the ResearchBrief or user thesis bullets. The editor and deterministic cleanup enforce this.
- Web citation IDs are `[S1]`, `[S2]`; local IDs are `[L1]`, `[L2]`. Invalid IDs are removed.
- Hard-banned terms must not survive the final article. The list is in `src/style_rules.py`.
- No three-bullet summary endings at the end of sections.
- Preserve the stub prompt markers `[[TASK:SEARCH_QUERIES]]`, `[[TASK:OUTLINE]]`, `[[TASK:SECTION]]`, `[[TASK:EDIT]]`, `<<<ARTICLE>>>`, and `<<<END_ARTICLE>>>`. They make offline plumbing tests possible.
- Index signatures prevent stub embeddings and real nomic embeddings from being mixed.
- Raw sentence splitting must protect abbreviations such as `U.S.`; otherwise duplicate removal and numeric cleanup will delete fragments.
- Reject editor output that loses the required H2 structure or contains broken fragments, and fall back to the deterministic draft cleanup.
- The final cadence check warns when burstiness or the short/long sentence mix drifts outside range; do not run the stricter humanization pass at the cost of grammar.

## Test workflow after changes

1. `.\.venv\Scripts\python.exe -c "import langchain_ollama, langgraph, chromadb, ddgs, trafilatura, pymupdf, docx, rich, pydantic; print('ok')"`
2. `.\.venv\Scripts\python.exe main.py ingest --stub`
3. `.\.venv\Scripts\python.exe main.py write --topic "China's rare-earth export controls and the limits of US decoupling" --thesis "Processing capacity is the bottleneck; price floors do not create engineers; watch licensing queues" --stub --no-web`
4. Confirm a Markdown draft and a critique file appear in `output/`, with two non-negative metric tables, zero banned hits, and zero unmatched figures.
5. If Ollama is available, rebuild with real embeddings and run a live or `--no-web` trial.
6. If dependencies changed, run setup verification and update `requirements.txt` deliberately.

## Style rules to preserve

- Bans: delve, tapestry, testament, crucial, pivotal, landscape, underscore, moreover, furthermore, in conclusion, it is important to note, in today's fast-paced, game-changer, game changer, nuanced, multifaceted, and "not just X, but Y" constructions.
- Favor 5-8 word punchy assertions mixed with 22-32 word analytical sentences.
- Active voice, named actors, dates, bilateral figures, and physical or administrative chokepoints.
- No bullet-list section endings.
- Concise, direct CLI communication. No emojis in generated files or terminal output unless the user requests them.

## Known pitfalls

- DDGS can rate-limit. The pipeline must degrade to snippets or local-only evidence, not crash.
- `ollama` must be running; model pulls are multi-gigabyte and should stay on D:.
- Qwen3 may emit thinking blocks; `src/llm.py` disables reasoning where supported, strips think tags, and appends `/no_think` as a fallback.
- Chroma metadata only supports scalar values.
- A changed source file must reindex without leaving duplicate chunks.
- The style metrics are heuristics, not guarantees about AI detectors. Do not claim otherwise in docs.

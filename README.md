# Geopolitics Writer

A zero-cost, fully local pipeline for long-form geopolitical and economic analysis. Ollama writes and embeds, ChromaDB stores your research, DuckDuckGo supplies fresh reporting, and the editor enforces your voice while auditing facts and banned phrases.

Everything is designed for Windows with an NVIDIA RTX 3050 (6 GB) and 24 GB system RAM. The project lives at `D:\geopolitics-writer\geopolitics-writer`; no project files, virtual environments, caches, or Ollama models are written to C:.

## What it does

1. Ingests PDFs, DOCX, Markdown, and TXT from `data/sources/` into a persistent local vector library.
2. Turns a topic and your thesis bullets into four targeted web queries.
3. Searches DuckDuckGo, extracts full articles with trafilatura, and merges that evidence with local chunks.
4. Builds a claim-evidence-counterargument outline.
5. Drafts section by section in your voice using 2-4 style anchors from `data/style_samples/`.
6. Runs an adversarial humanization and fact-check pass.
7. Saves the article with a canonical Sources block and a separate structural critique report.

## Requirements

- Windows 10 or 11.
- Python 3.11, 3.12, or 3.13. This build was validated on Python 3.13. Avoid Python 3.14 until every dependency ships wheels for it.
- Ollama installed: `winget install Ollama.Ollama` or download it from https://ollama.com.
- Roughly 10 GB of free space on D: for the virtual environment, ChromaDB, and models.

No API keys. No paid services. No cloud calls other than DuckDuckGo search and the article pages you retrieve.

## Quick start on Windows

```powershell
cd D:\geopolitics-writer\geopolitics-writer
powershell -ExecutionPolicy Bypass -File .\setup.ps1
.\.venv\Scripts\python.exe main.py ingest
.\.venv\Scripts\python.exe main.py write --topic "China's rare-earth export controls and the limits of US decoupling" --thesis "Processing capacity is the real bottleneck; price floors buy time but not engineers; watch licensing queues rather than press releases" --words 1400
```

The setup script:

- Creates `.venv` on D: and installs the pinned dependencies.
- Points pip, temporary files, and Chroma telemetry caches at the project folder.
- Sets `OLLAMA_MODELS` to `D:\geopolitics-writer\geopolitics-writer\.ollama-models` for the current user so models stay off C:.
- Starts Ollama if the API is not reachable.
- Pulls `qwen3:8b` and `nomic-embed-text` if they are missing.
- Verifies all imports.

If Ollama is already running from the tray before setup sets `OLLAMA_MODELS`, restart it once so it picks up the new model directory.

## Commands

```powershell
# Index data/sources. Skips files whose SHA-256 has not changed.
.\.venv\Scripts\python.exe main.py ingest

# Drop and rebuild the local index.
.\.venv\Scripts\python.exe main.py ingest --reset

# Fully interactive: prompts for topic, two required thesis bullets, an optional third, and word count.
.\.venv\Scripts\python.exe main.py

# Web-free run using only local research.
.\.venv\Scripts\python.exe main.py write --topic "..." --thesis "..." --no-web

# Plumbing test with no Ollama calls. Output is intentionally generic.
.\.venv\Scripts\python.exe main.py write --topic "..." --thesis "..." --stub --no-web
.\.venv\Scripts\python.exe main.py ingest --stub
```

Other useful flags:

- `--words 1800` changes the target length.
- `--model gemma3:4b` uses a smaller model. If `qwen3:8b` is requested and missing, the pipeline tries `gemma3:4b` and then `llama3.1:8b`.
- `--debug` prints tracebacks.

## Project layout

```
.
├── main.py                  CLI, output writing, reports
├── setup.ps1                Windows setup
├── setup.sh                 Linux/macOS parity script
├── requirements.txt         Pinned dependency set
├── data/
│   ├── sources/             Your research library
│   └── style_samples/       Your published articles as voice anchors
├── src/
│   ├── config.py            Paths, models, context limits
│   ├── llm.py               Ollama chat, embeddings, stub mode, model checks
│   ├── style_rules.py       Bans, cadence rules, style metrics, fact-check helpers
│   ├── ingest.py            Parsing, chunking, SHA-256 skip logic, ChromaDB upserts
│   ├── researcher.py        Query generation, DDGS, trafilatura, local retrieval
│   └── graph.py             LangGraph state machine and node prompts
├── chroma_db/               Persistent vector store and index state
├── output/                  Drafts and critique reports
├── .ollama-models/          Ollama model blobs (set via OLLAMA_MODELS)
└── .venv/                   Python environment
```

## How the LangGraph pipeline works

```
START
  -> research_node   live web + top-k local RAG chunks -> ResearchBrief
  -> outline_node    H1 thesis, four analytical H2 sections,
                     counter-argument/risk, strategic takeaway
  -> draft_node      section-by-section drafting at temperature 0.75,
                     conditioned on your style samples
  -> editor_node     burstiness rewrite, active voice, banned-term removal,
                     numeric verification against the brief, citation repair
  -> END
```

The research brief stores every source with a stable ID. Web sources are `[S1]`, `[S2]` and so on. Local chunks are `[L1]`, `[L2]`. Those IDs survive into the article and into the Sources block.

## Adding your voice

Put 2-4 published articles in `data/style_samples/` as `.md` or `.txt`. The drafting and editing prompts read all files, up to about 5,200 characters combined. More is not better: two sharp, representative pieces usually beat four long ones.

The placeholder sample is intentionally written in a concrete, first-person analytical register. Replace it. If you leave it in place, expect drafts to echo its facts and phrasing. The loader strips HTML comments but otherwise uses the raw text, so do not paste syndicated boilerplate or legal disclaimers into a sample.

## Adding research

Drop PDFs, DOCX files, Markdown notes, or TXT files into `data/sources/` and run `main.py ingest`. Metadata records the filename, section or page, chunk index, SHA-256, kind, and ingestion timestamp.

- Changing a file's content causes a re-index of that file.
- Deleting a file prunes its chunks on the next ingest.
- PDFs are chunked page by page.
- DOCX headings become section names.
- Markdown headings become section names.
- Chunks target roughly 1,200 characters with a 200-character overlap.

Index signatures prevent silent mode mixing. A stub-built index is rebuilt automatically when you ingest with real Ollama embeddings, and the reverse is also true.

## Style and fact-check controls

The hard ban list is checked case-insensitively:

`delve`, `tapestry`, `testament`, `crucial`, `pivotal`, `landscape`, `underscore`, `moreover`, `furthermore`, `in conclusion`, `it is important to note`, `in today's fast-paced`, `game-changer`, `game changer`, `nuanced`, `multifaceted`, and `not just X, but Y` symmetry templates.

The editor is instructed to:

- Alternate 5-8 word assertions with 22-32 word multi-clause sentences.
- Keep active voice and name concrete actors, dates, figures, and chokepoints.
- Eliminate bullet-point section endings.
- Preserve only valid citation IDs.
- Delete any number or date not found in the ResearchBrief.

After editing, the local checker prints and saves:

- Word count, sentence count, mean length, sentence-length standard deviation.
- Burstiness, defined as `std / mean` of sentence lengths.
- Short-sentence share (`<= 8` words) and long-sentence share (`>= 22` words).
- Lexical diversity as raw type-token ratio.
- Banned-term hits and bullet-ending sections.
- Unsupported numeric claims before and after editing.

Deterministic cleanup also removes exact repeated sentences (whole sentences only, with abbreviation-aware splitting), rejects editor output that loses the required H2 structure or contains broken fragments, and prints a cadence warning when burstiness or the short/long sentence mix is out of range. The critique file records removed sentences, citation repairs, research notes, the full outline, web sources, local evidence, and editor interventions.

These are local heuristics. They reduce model tells and force better evidence discipline, but no pipeline can guarantee a specific result from every third-party detector. Edit the output before publishing.

## Models and VRAM

- Primary model: `qwen3:8b`, temperature 0.75 for drafting, 6,500-9,000 character evidence packs, 8,192-token context.
- Qwen3 thinking is disabled through the Ollama client where supported; `/no_think` remains as a fallback. This cuts latency and prevents short calls from returning empty content.
- On a 6 GB RTX 3050, Qwen3 8B in 4-bit quantization fits tightly and may spill some layers to CPU. Expect several minutes for a full article.
- `gemma3:4b` is a faster fallback with less analytical depth. `llama3.1:8b` is another fallback.
- Embeddings: `nomic-embed-text`, executed locally through Ollama.
- Ollama must be running at `http://localhost:11434`. Override with `OLLAMA_BASE_URL` or `OLLAMA_HOST` if needed.

## Troubleshooting

**Ollama is not reachable.** Open the Ollama app or run `ollama serve`, then retry. `setup.ps1` starts it and waits for the API.

**Model missing.** Pull it manually:

```powershell
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

**Models are landing on C:.** Set the user environment variable and restart Ollama:

```powershell
[Environment]::SetEnvironmentVariable("OLLAMA_MODELS", "D:\geopolitics-writer\geopolitics-writer\.ollama-models", "User")
```

**DuckDuckGo rate limits or blocked extraction.** The pipeline falls back to search snippets and records the failure in the research notes. Wait a few minutes, retry, or use `--no-web` with a strong local library.

**Vector index mismatch.** Run `main.py ingest --reset` with the same mode (stub or real) you intend to use for writing.

**Slow drafting.** Reduce `--words`, set `WRITER_MODEL=gemma3:4b`, or close other GPU workloads. Keep style samples and sources focused; gigantic prompts slow every section.

**Python dependency errors.** Use Python 3.13. If a dependency lacks a wheel, update `requirements.txt` deliberately and re-run setup. Do not switch to Python 3.14 casually.

**Article sounds generic.** Replace the placeholder style sample with your real work. The voice prompt can only imitate what it can see.

## Privacy and cost

- Ollama models run locally.
- ChromaDB persists to `./chroma_db`.
- No paid search or LLM keys exist in the code.
- Web research sends queries to DuckDuckGo and fetches public article URLs.
- Chroma telemetry is disabled through environment variables.
- All generated drafts and critique reports are written to `./output`.

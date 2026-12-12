#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export TMPDIR="$ROOT/.cache/tmp"
export ANONYMIZED_TELEMETRY=False
export CHROMA_TELEMETRY_ENABLED=False
mkdir -p "$PIP_CACHE_DIR" "$TMPDIR" "$ROOT/data/sources" "$ROOT/data/style_samples" "$ROOT/output"

PYTHON_BIN=""
for candidate in python3.13 python3.12 python3.11 python3; do
    if command -v "$candidate" >/dev/null 2>&1; then
        version="$("$candidate" -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')")"
        case "$version" in
            3.11|3.12|3.13) PYTHON_BIN="$candidate"; break ;;
        esac
    fi
done
if [ -z "$PYTHON_BIN" ]; then
    echo "Python 3.11-3.13 is required." >&2
    exit 1
fi

if [ ! -x "$ROOT/.venv/bin/python" ]; then
    "$PYTHON_BIN" -m venv "$ROOT/.venv"
fi
source "$ROOT/.venv/bin/activate"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r "$ROOT/requirements.txt"
python -c "import langchain_ollama, langgraph, chromadb, ddgs, trafilatura, pymupdf, docx, rich, pydantic; print('imports ok')"

if ! command -v ollama >/dev/null 2>&1; then
    echo "Ollama is not installed. Install it from https://ollama.com and re-run." >&2
    exit 1
fi

if ! curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
    ollama serve >"$ROOT/setup-logs/ollama-serve.log" 2>&1 &
    for _ in $(seq 1 30); do
        sleep 1
        if curl -fsS http://localhost:11434/api/tags >/dev/null 2>&1; then
            break
        fi
    done
fi

for model in qwen3:8b nomic-embed-text; do
    if ! ollama list | grep -q "$model"; then
        ollama pull "$model"
    fi
done

echo
echo "Setup complete. Commands:"
echo "  source .venv/bin/activate"
echo "  python main.py ingest"
echo "  python main.py write --topic \"...\" --thesis \"...; ...\" --words 1400"

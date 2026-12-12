from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
SOURCES_DIR = DATA_DIR / "sources"
STYLE_SAMPLES_DIR = DATA_DIR / "style_samples"
OUTPUT_DIR = ROOT / "output"
CHROMA_DIR = ROOT / "chroma_db"
CACHE_DIR = ROOT / ".cache"

os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")
os.environ.setdefault("CHROMA_TELEMETRY_ENABLED", "False")

def _ollama_base_url() -> str:
    raw = (
        os.environ.get("OLLAMA_BASE_URL")
        or os.environ.get("OLLAMA_HOST")
        or "http://localhost:11434"
    ).strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw
    return raw

OLLAMA_BASE_URL = _ollama_base_url()
PRIMARY_MODEL = os.environ.get("WRITER_MODEL", "qwen3:8b")
FALLBACK_MODELS = ("gemma3:4b", "llama3.1:8b")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "nomic-embed-text")
COLLECTION_NAME = "geopolitics_sources"
DEFAULT_WORDS = 1400
DEFAULT_TOP_K = 8
NUM_CTX = int(os.environ.get("WRITER_NUM_CTX", "8192"))

STYLE_SAMPLE_CHAR_LIMIT = 5200
OUTLINE_EVIDENCE_CHARS = 9000
DRAFT_EVIDENCE_CHARS = 8000
EDITOR_EVIDENCE_CHARS = 6500
EDITOR_STYLE_CHARS = 2600

def ensure_dirs() -> None:
    for directory in (SOURCES_DIR, STYLE_SAMPLES_DIR, OUTPUT_DIR, CHROMA_DIR):
        directory.mkdir(parents=True, exist_ok=True)

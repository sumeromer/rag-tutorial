"""Project-wide constants and device selection."""
from __future__ import annotations

import os
from pathlib import Path

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
INDEX_DIR = ROOT_DIR / "faiss_index"
DATA_DIR.mkdir(exist_ok=True)
INDEX_DIR.mkdir(exist_ok=True)

EU_AI_ACT_URL = "https://eur-lex.europa.eu/legal-content/DE/TXT/HTML/?uri=OJ:L_202401689"
HTML_CACHE = DATA_DIR / "eu_ai_act_de.html"

EMBED_MODEL = "BAAI/bge-m3"
EMBED_INDEX_NAME = "v2_bgem3"
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
READER_MODEL = "Qwen/Qwen2.5-14B-Instruct"

MAX_EMBED_TOKENS = 480
BUDGET_TOKENIZER_MODEL = "intfloat/multilingual-e5-base"

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = pick_device()

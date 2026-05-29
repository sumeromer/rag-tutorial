"""Step 2 — structural chunking + Absatz-aware sub-splitting."""
from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from transformers import AutoTokenizer

from .config import BUDGET_TOKENIZER_MODEL, EU_AI_ACT_URL, MAX_EMBED_TOKENS

RECITAL_END_PATTERN = re.compile(r"FOLGENDE\s+VERORDNUNG\s+ERLASSEN", re.IGNORECASE)
RECITAL_PATTERN = re.compile(r"^\((\d+)\)\s*$", re.MULTILINE)
ARTICLE_HEADER = re.compile(r"^Artikel\s+(\d+)\s*$", re.MULTILINE)
ANNEX_HEADER = re.compile(r"^ANHANG\s+([IVX]+)\s*$", re.MULTILINE)
ABSATZ_PATTERN = re.compile(r"(?m)^\((\d+)\)\s+")


@lru_cache(maxsize=1)
def _tokenizer():
    return AutoTokenizer.from_pretrained(BUDGET_TOKENIZER_MODEL)


@lru_cache(maxsize=1)
def _fallback_splitter():
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        _tokenizer(),
        chunk_size=MAX_EMBED_TOKENS,
        chunk_overlap=int(MAX_EMBED_TOKENS * 0.1),
        add_start_index=True,
        strip_whitespace=True,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
    )


def n_tokens(text: str) -> int:
    return len(_tokenizer().encode(text, add_special_tokens=False))


def _find_preamble_end(text: str) -> int:
    m = RECITAL_END_PATTERN.search(text)
    if m:
        return m.start()
    m = re.search(r"^Artikel\s+1\s*$", text, re.MULTILINE)
    if m:
        return m.start()
    raise ValueError("Could not locate preamble end.")


def extract_recitals(text: str) -> list[dict]:
    end = _find_preamble_end(text)
    preamble = text[:end]
    matches = list(RECITAL_PATTERN.finditer(preamble))
    out = []
    for i, m in enumerate(matches):
        num = int(m.group(1))
        start = m.end()
        stop = matches[i + 1].start() if i + 1 < len(matches) else len(preamble)
        body = preamble[start:stop].strip()
        if len(body) < 20:
            continue
        out.append(
            {
                "type": "Erwägungsgrund",
                "number": str(num),
                "title": f"Erwägungsgrund ({num})",
                "text": body,
            }
        )
    return out


def extract_articles(text: str) -> list[dict]:
    start = _find_preamble_end(text)
    annex_start = re.search(r"^ANHANG\s+I\s*$", text[start:], re.MULTILINE)
    end = start + annex_start.start() if annex_start else len(text)
    region = text[start:end]
    matches = list(ARTICLE_HEADER.finditer(region))
    out = []
    for i, m in enumerate(matches):
        num = int(m.group(1))
        after = region[m.end():]
        tm = re.search(r"\n\s*([^\n]+)", after)
        title = tm.group(1).strip() if tm else ""
        body_start = m.end() + (tm.end() if tm else 0)
        body_stop = matches[i + 1].start() if i + 1 < len(matches) else len(region)
        body = region[body_start:body_stop].strip()
        if len(body) < 20:
            continue
        out.append(
            {
                "type": "Artikel",
                "number": str(num),
                "title": f"Artikel {num} — {title}",
                "text": body,
            }
        )
    return out


def extract_annexes(text: str) -> list[dict]:
    matches = list(ANNEX_HEADER.finditer(text))
    out = []
    for i, m in enumerate(matches):
        roman = m.group(1)
        after = text[m.end():]
        tm = re.search(r"\n\s*([^\n]+)", after)
        title = tm.group(1).strip() if tm else ""
        body_start = m.end() + (tm.end() if tm else 0)
        body_stop = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        body = text[body_start:body_stop].strip()
        out.append(
            {
                "type": "Anhang",
                "number": roman,
                "title": f"Anhang {roman} — {title}",
                "text": body,
            }
        )
    return out


def _split_article_by_absatz(text: str) -> list[tuple[str | None, str]]:
    matches = list(ABSATZ_PATTERN.finditer(text))
    if not matches:
        return [(None, text)]
    parts = []
    head = text[: matches[0].start()].strip()
    if head:
        parts.append((None, head))
    for i, m in enumerate(matches):
        absatz = m.group(1)
        start = m.end()
        stop = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        parts.append((absatz, text[start:stop].strip()))
    return parts


def to_documents(raw_chunks: list[dict]) -> list[Document]:
    splitter = _fallback_splitter()
    docs: list[Document] = []
    for c in raw_chunks:
        meta_base = {
            "type": c["type"],
            "number": c["number"],
            "title": c["title"],
            "source_url": EU_AI_ACT_URL,
        }
        text = c["text"]
        if n_tokens(text) <= MAX_EMBED_TOKENS:
            docs.append(Document(page_content=text, metadata=dict(meta_base)))
            continue
        if c["type"] == "Artikel":
            for absatz, body in _split_article_by_absatz(text):
                meta = dict(meta_base)
                if absatz:
                    meta["absatz"] = absatz
                if n_tokens(body) <= MAX_EMBED_TOKENS:
                    docs.append(Document(page_content=body, metadata=meta))
                else:
                    for i, sub in enumerate(splitter.split_text(body), 1):
                        m = dict(meta)
                        m["part"] = i
                        docs.append(Document(page_content=sub, metadata=m))
        else:
            for i, sub in enumerate(splitter.split_text(text), 1):
                m = dict(meta_base)
                m["part"] = i
                docs.append(Document(page_content=sub, metadata=m))
    return docs


def build_documents(plain_text: str) -> list[Document]:
    raw = extract_recitals(plain_text) + extract_articles(plain_text) + extract_annexes(plain_text)
    return to_documents(raw)

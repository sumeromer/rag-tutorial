"""Step 1 — load and normalize the source HTML."""
from __future__ import annotations

import re

import requests
from bs4 import BeautifulSoup

from .config import EU_AI_ACT_URL, HTML_CACHE


def normalize(text: str) -> str:
    text = re.sub(r"\[\(\d+\)\]", " ", text)
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    return text


def _download_html() -> None:
    print("[data] Downloading EU AI Act from EUR-Lex…")
    r = requests.get(EU_AI_ACT_URL, timeout=60, headers={"Accept-Language": "de"})
    r.raise_for_status()
    HTML_CACHE.parent.mkdir(parents=True, exist_ok=True)
    HTML_CACHE.write_bytes(r.content)
    print(f"[data] Saved to {HTML_CACHE} ({HTML_CACHE.stat().st_size // 1024} KB)")


def load_plain_text() -> str:
    if not HTML_CACHE.exists():
        _download_html()
    raw_html = HTML_CACHE.read_text(encoding="utf-8")
    soup = BeautifulSoup(raw_html, "lxml-xml")
    return normalize(soup.get_text("\n", strip=True))

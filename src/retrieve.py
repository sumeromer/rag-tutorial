"""Step 3 — index (BGE-M3 dense) + BM25 + RRF fusion + cross-encoder reranking."""
from __future__ import annotations

import re
import time

import numpy as np
from langchain_community.vectorstores import FAISS
from langchain_community.vectorstores.utils import DistanceStrategy
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from .config import DEVICE, EMBED_INDEX_NAME, EMBED_MODEL, INDEX_DIR, RERANKER_MODEL

_WORD = re.compile(r"[A-Za-zÄÖÜäöüß][A-Za-zÄÖÜäöüß0-9-]*")
TYPE_BOOST = {"Artikel": 1.00, "Anhang": 0.95, "Erwägungsgrund": 0.80}


def tokenize_de(text: str) -> list[str]:
    """Lowercased German tokenizer that keeps hyphens (`Hochrisiko-KI-System`)."""
    return [w.lower() for w in _WORD.findall(text)]


def build_or_load_index(documents: list[Document]) -> FAISS:
    embedder = HuggingFaceEmbeddings(
        model_name=EMBED_MODEL,
        model_kwargs={"device": DEVICE},
        encode_kwargs={"normalize_embeddings": True},
    )
    path = INDEX_DIR / EMBED_INDEX_NAME
    if (path / "index.faiss").exists():
        return FAISS.load_local(str(path), embedder, allow_dangerous_deserialization=True)
    print(f"[index] building over {len(documents)} chunks…")
    t0 = time.time()
    vs = FAISS.from_documents(documents, embedder, distance_strategy=DistanceStrategy.COSINE)
    print(f"[index] done in {time.time() - t0:.1f}s")
    vs.save_local(str(path))
    return vs


class Retriever:
    """Hybrid retriever: BM25 ⊕ dense → RRF → cross-encoder reranker."""

    def __init__(self, documents: list[Document], vector_store: FAISS):
        self.documents = documents
        self.vector_store = vector_store
        self.bm25 = BM25Okapi(
            [tokenize_de(d.page_content + " " + d.metadata["title"]) for d in documents]
        )
        self._doc_key_to_idx = {
            (d.metadata["title"], d.page_content[:80]): i for i, d in enumerate(documents)
        }
        self.reranker = CrossEncoder(RERANKER_MODEL, max_length=512, device=DEVICE)

    def _bm25(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize_de(query))
        idx = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in idx]

    def _dense(self, query: str, k: int) -> list[tuple[int, float]]:
        hits = self.vector_store.similarity_search_with_score(query, k=k)
        out: list[tuple[int, float]] = []
        for doc, score in hits:
            key = (doc.metadata["title"], doc.page_content[:80])
            if key in self._doc_key_to_idx:
                out.append((self._doc_key_to_idx[key], float(score)))
        return out

    @staticmethod
    def _rrf(rankings: list[list[tuple[int, float]]], k_const: int = 60) -> list[int]:
        fused: dict[int, float] = {}
        for ranking in rankings:
            for rank, (doc_idx, _s) in enumerate(ranking, 1):
                fused[doc_idx] = fused.get(doc_idx, 0.0) + 1.0 / (k_const + rank)
        return [i for i, _ in sorted(fused.items(), key=lambda kv: kv[1], reverse=True)]

    def hybrid(self, query: str, k_each: int = 20, k_out: int = 20) -> list[Document]:
        fused_ids = self._rrf([self._dense(query, k_each), self._bm25(query, k_each)])[:k_out]
        return [self.documents[i] for i in fused_ids]

    def rerank(self, query: str, docs: list[Document], top_k: int = 5) -> list[Document]:
        if not docs:
            return []
        scores = self.reranker.predict([(query, d.page_content) for d in docs])
        scores = [
            s * TYPE_BOOST.get(d.metadata["type"], 1.0)
            for s, d in zip(scores, docs, strict=True)
        ]
        order = np.argsort(scores)[::-1]
        seen, out = set(), []
        for i in order:
            title = docs[i].metadata["title"]
            if title in seen:
                continue
            seen.add(title)
            out.append(docs[i])
            if len(out) == top_k:
                break
        return out

    def retrieve(self, query: str, n_candidates: int = 20, n_keep: int = 5) -> list[Document]:
        candidates = self.hybrid(query, k_each=n_candidates, k_out=n_candidates)
        return self.rerank(query, candidates, top_k=n_keep)

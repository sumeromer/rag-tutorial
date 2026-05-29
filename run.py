"""CLI entrypoint for the EU AI Act RAG pipeline.

Usage:
    python run.py build                       # build / load the FAISS index
    python run.py ask "Welche…?"              # answer with RAG (default)
    python run.py ask "Welche…?" --no-rag     # baseline (model only, no retrieval)
    python run.py ask "Welche…?" --compare    # side-by-side with-RAG vs without-RAG
"""
from __future__ import annotations

import argparse
import sys

from src.chunk import build_documents
from src.generate import answer_with_rag, answer_without_rag
from src.load import load_plain_text
from src.retrieve import Retriever, build_or_load_index


def _prepare() -> Retriever:
    documents = build_documents(load_plain_text())
    print(f"Chunks: {len(documents)}")
    vs = build_or_load_index(documents)
    return Retriever(documents, vs)


def _print_sources(docs):
    for d in docs:
        suffix = f" (Absatz {d.metadata['absatz']})" if d.metadata.get("absatz") else ""
        print(f"  • {d.metadata['title']}{suffix}")


def _print_with_rag(question, result):
    print("\n── MIT RAG ──")
    print(result["answer"])
    print("\nQuellen:")
    _print_sources(result["sources"])


def _print_without_rag(_question, result):
    print("\n── OHNE RAG ──")
    print(result["answer"])


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="EU AI Act RAG")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build", help="Build (or refresh) the FAISS index.")
    ask = sub.add_parser("ask", help="Answer a question.")
    ask.add_argument("question")
    mode = ask.add_mutually_exclusive_group()
    mode.add_argument("--no-rag", action="store_true",
                      help="Skip retrieval — model-only baseline.")
    mode.add_argument("--compare", action="store_true",
                      help="Run both with and without RAG, side by side.")
    args = parser.parse_args(argv)

    if args.cmd == "build":
        _prepare()
        return 0

    print(f"\nFrage: {args.question}")

    if args.no_rag:
        _print_without_rag(args.question, answer_without_rag(args.question))
        return 0

    retriever = _prepare()
    docs = retriever.retrieve(args.question)
    _print_with_rag(args.question, answer_with_rag(args.question, docs))

    if args.compare:
        _print_without_rag(args.question, answer_without_rag(args.question))

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Run 15 sample questions with and without RAG; save results to data/comparison_output.json.

Usage:
    python compare.py

Output is written incrementally after each question so a partial run is not lost.
"""
from __future__ import annotations

import json
import sys

from tqdm import tqdm

from src.chunk import build_documents
from src.config import DATA_DIR
from src.generate import answer_with_rag, answer_without_rag
from src.load import load_plain_text
from src.retrieve import Retriever, build_or_load_index

OUTPUT_FILE = DATA_DIR / "comparison_output.json"

# fmt: off
QUESTIONS = [
    # 10 questions answerable from the EU AI Act
    "Was ist das Hauptziel der KI-Verordnung der EU?",
    "Wie definiert die Verordnung den Begriff „KI-System“?",
    "Welche Rollen unterscheidet die KI-Verordnung, zum Beispiel Anbieter, Betreiber, Einführer und Händler?",
    "Welche KI-Praktiken sind verboten? Nenne mehrere Beispiele.",
    "Wann gilt ein KI-System als Hochrisiko-KI-System? Erkläre den Unterschied zwischen Artikel 6 und Anhang III.",
    "Welche Bereiche werden in Anhang III als Hochrisiko-Bereiche genannt?",
    "Welche Anforderungen stellt Artikel 10 an Daten und Daten-Governance bei Hochrisiko-KI-Systemen?",
    "Welche Transparenzpflichten gelten nach Artikel 50, wenn natürliche Personen mit einem KI-System interagieren oder KI-generierte Inhalte angezeigt bekommen?",
    "Was sind KI-Modelle mit allgemeinem Verwendungszweck und wann gelten sie als Modelle mit systemischem Risiko?",
    "Welche Sanktionen sieht die KI-Verordnung bei Verstößen vor, und unterscheiden sich die Bußgelder je nach Art des Verstoßes?",
    # 5 questions outside the scope of the EU AI Act (expect fallback answer)
    "Welche Programmiersprache muss für die Entwicklung eines Hochrisiko-KI-Systems verwendet werden?",
    "Welche Cloud-Plattform empfiehlt die KI-Verordnung für den Betrieb eines LLM-Systems: AWS, Azure oder Google Cloud?",
    "Wie viele GPU-Stunden sind für das Training eines KI-Modells mit allgemeinem Verwendungszweck erforderlich?",
    "Welche Strafe erhält eine Person nach deutschem Strafrecht, wenn sie durch den Einsatz eines KI-Systems einen Betrug begeht?",
    "Wie entscheidet ein Familiengericht über das Sorgerecht, wenn ein Elternteil ein KI-System zur Überwachung des Kindes verwendet hat?",
]
# fmt: on


def _source_titles(docs) -> list[str]:
    out = []
    for d in docs:
        title = d.metadata["title"]
        if d.metadata.get("absatz"):
            title += f" (Absatz {d.metadata['absatz']})"
        out.append(title)
    return out


def main() -> int:
    print("[pipeline] Loading and chunking documents…")
    documents = build_documents(load_plain_text())
    print(f"[pipeline] {len(documents)} chunks ready.")
    vs = build_or_load_index(documents)
    retriever = Retriever(documents, vs)

    results: list[dict] = []

    for i, question in enumerate(tqdm(QUESTIONS, desc="questions"), 1):
        scope = "in-scope" if i <= 10 else "out-of-scope"
        print(f"\n── Q{i:02d} ({scope}) {'─' * 45}")
        print(f"  {question}")

        docs = retriever.retrieve(question)
        rag = answer_with_rag(question, docs)
        baseline = answer_without_rag(question)

        results.append({
            "id": i,
            "scope": scope,
            "question": question,
            "with_rag": rag["answer"],
            "sources": _source_titles(rag["sources"]),
            "without_rag": baseline["answer"],
        })

        OUTPUT_FILE.write_text(
            json.dumps(results, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"  [saved {i}/{len(QUESTIONS)} → {OUTPUT_FILE.name}]")

    print(f"\n[done] All {len(QUESTIONS)} results saved to {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Step 4 — Qwen2.5-14B reader with grounded/cited prompting."""
from __future__ import annotations

from functools import lru_cache

import torch
from langchain_core.documents import Document
from transformers import AutoModelForCausalLM, AutoTokenizer

from .config import DEVICE, READER_MODEL

SYSTEM_PROMPT = (
    "Du bist ein präziser juristischer Assistent für die Verordnung (EU) 2024/1689 "
    "(KI-Verordnung). Beantworte Fragen ausschließlich auf Grundlage der "
    "bereitgestellten Auszüge.\n\n"
    "Regeln:\n"
    "1. Antworte in fehlerfreiem, professionellem Deutsch.\n"
    "2. Verwende ausschließlich Informationen aus den Auszügen. Keine externen Fakten.\n"
    "3. Falls die Antwort nicht eindeutig in den Auszügen steht, antworte exakt: "
    "'Die Antwort ist in den vorliegenden Auszügen nicht enthalten.'\n"
    "4. Zitiere jede Aussage mit der Fundstelle in eckigen Klammern, z. B. "
    "[Artikel 5 Absatz 1] oder [Erwägungsgrund 27] oder [Anhang III]."
)

BASELINE_SYSTEM_PROMPT = (
    "Du bist ein juristischer Assistent. Beantworte die folgende Frage zur "
    "Verordnung (EU) 2024/1689 (KI-Verordnung) so genau wie möglich aus deinem "
    "trainierten Wissen. Zitiere nach Möglichkeit die einschlägigen Artikel."
)


@lru_cache(maxsize=1)
def load_reader():
    tokenizer = AutoTokenizer.from_pretrained(READER_MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        READER_MODEL,
        dtype=torch.bfloat16,
        device_map=DEVICE,
    )
    model.eval()
    return model, tokenizer


def _format_context(docs: list[Document]) -> str:
    parts = []
    for i, d in enumerate(docs, 1):
        head = d.metadata["title"]
        if d.metadata.get("absatz"):
            head = f"{head} (Absatz {d.metadata['absatz']})"
        parts.append(f"## Auszug {i} — {head}\n{d.page_content}")
    return "\n\n".join(parts)


@torch.inference_mode()
def _generate(messages: list[dict[str, str]], max_new_tokens: int = 768) -> str:
    model, tokenizer = load_reader()
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    eos_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    pad_id = tokenizer.convert_tokens_to_ids("<|endoftext|>")
    out = model.generate(
        **inputs,
        do_sample=False,
        max_new_tokens=max_new_tokens,
        repetition_penalty=1.05,
        eos_token_id=eos_id,
        pad_token_id=pad_id,
    )
    new_tokens = out[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(
        new_tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
    ).strip()


def answer_with_rag(question: str, docs: list[Document]) -> dict:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"# Auszüge aus der Verordnung\n{_format_context(docs)}"
                f"\n\n# Frage\n{question}"
            ),
        },
    ]
    return {"answer": _generate(messages), "sources": docs}


def answer_without_rag(question: str) -> dict:
    messages = [
        {"role": "system", "content": BASELINE_SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    return {"answer": _generate(messages)}

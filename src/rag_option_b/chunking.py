from __future__ import annotations

import re
from typing import Callable

from .models import Chunk, Document


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _fixed_size_chunks(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks


def _sentence_window_chunks(text: str, window_size: int, stride: int) -> list[str]:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(text) if s.strip()]
    chunks: list[str] = []
    for i in range(0, len(sentences), stride):
        chunk = " ".join(sentences[i : i + window_size]).strip()
        if chunk:
            chunks.append(chunk)
        if i + window_size >= len(sentences):
            break
    return chunks


def chunk_documents(
    documents: list[Document],
    strategy: str,
    fixed_size: int = 380,
    fixed_overlap: int = 70,
    sentence_window_size: int = 3,
    sentence_stride: int = 2,
) -> list[Chunk]:
    strategy_map: dict[str, Callable[[str], list[str]]] = {
        "fixed": lambda txt: _fixed_size_chunks(txt, fixed_size, fixed_overlap),
        "sentence_window": lambda txt: _sentence_window_chunks(txt, sentence_window_size, sentence_stride),
    }

    if strategy not in strategy_map:
        raise ValueError(f"Unknown chunking strategy: {strategy}")

    all_chunks: list[Chunk] = []
    for doc in documents:
        for idx, chunk_text in enumerate(strategy_map[strategy](doc.text), start=1):
            all_chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_c{idx}",
                    doc_id=doc.doc_id,
                    text=chunk_text,
                )
            )
    return all_chunks

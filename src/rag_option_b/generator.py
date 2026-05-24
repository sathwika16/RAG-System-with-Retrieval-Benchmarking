from __future__ import annotations

import re
from dataclasses import dataclass

from .models import RetrievedChunk


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _keywords(query: str) -> set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z0-9]+", query) if len(w) > 3}


@dataclass
class _SentenceCandidate:
    sentence: str
    chunk_id: str
    chunk_rank: int
    overlap: int


def _normalize_sentence(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _clean_markdown_artifacts(text: str) -> str:
    cleaned_lines: list[str] = []
    for line in text.splitlines():
        raw_line = line.strip()
        if raw_line.startswith("#"):
            continue
        line = raw_line
        if not line:
            continue
        line = re.sub(r"^[-*]\s+", "", line)
        cleaned_lines.append(line)
    return " ".join(cleaned_lines)


def _sentences_from_chunk(text: str) -> list[str]:
    clean_text = _clean_markdown_artifacts(text)
    return [_normalize_sentence(s) for s in _SENTENCE_SPLIT.split(clean_text) if _normalize_sentence(s)]


def _novelty_penalty(candidate: str, chosen: list[str]) -> float:
    if not chosen:
        return 0.0
    c_terms = _keywords(candidate)
    if not c_terms:
        return 0.0

    max_overlap_ratio = 0.0
    for existing in chosen:
        e_terms = _keywords(existing)
        if not e_terms:
            continue
        overlap = len(c_terms.intersection(e_terms))
        ratio = overlap / max(1, len(c_terms.union(e_terms)))
        if ratio > max_overlap_ratio:
            max_overlap_ratio = ratio

    # Penalize near-duplicate content.
    return max_overlap_ratio


def _select_diverse_evidence(
    query_keys: set[str],
    candidates: list[_SentenceCandidate],
    max_sentences: int,
) -> list[_SentenceCandidate]:
    selected: list[_SentenceCandidate] = []
    selected_texts: list[str] = []
    used_chunks: set[str] = set()

    # Greedy diversity-aware selection.
    while candidates and len(selected) < max_sentences:
        best_idx = -1
        best_score = -1e9

        for i, cand in enumerate(candidates):
            length_penalty = 0.15 if len(cand.sentence) > 260 else 0.0
            novelty = _novelty_penalty(cand.sentence, selected_texts)
            chunk_bonus = 0.25 if cand.chunk_id not in used_chunks else 0.0
            keyword_density = cand.overlap / max(1, len(_keywords(cand.sentence)))
            rank_bonus = 1.0 / (cand.chunk_rank + 1)

            score = (
                2.0 * cand.overlap
                + 1.5 * keyword_density
                + 0.8 * rank_bonus
                + chunk_bonus
                - 1.8 * novelty
                - length_penalty
            )

            if score > best_score:
                best_score = score
                best_idx = i

        chosen = candidates.pop(best_idx)
        selected.append(chosen)
        selected_texts.append(chosen.sentence)
        used_chunks.add(chosen.chunk_id)

    return selected


def generate_grounded_answer(query: str, retrieved: list[RetrievedChunk]) -> str:
    """Synthesizes a concise multi-chunk grounded answer with source citations."""
    if not retrieved:
        return "I could not retrieve enough context to answer this query."

    keys = _keywords(query)
    candidates: list[_SentenceCandidate] = []

    for rank, rc in enumerate(retrieved):
        for sentence in _sentences_from_chunk(rc.text):
            s = sentence.strip(" .")
            if not s:
                continue
            overlap = len(keys.intersection(_keywords(s)))
            if overlap == 0 and rank > 1:
                # Keep the search space focused for lower-ranked chunks.
                continue
            candidates.append(
                _SentenceCandidate(
                    sentence=s,
                    chunk_id=rc.chunk_id,
                    chunk_rank=rank,
                    overlap=overlap,
                )
            )

    if not candidates:
        fallback = retrieved[0].text[:280].strip()
        return f"Based on retrieved context: {fallback} [source: {retrieved[0].chunk_id}]"

    # Sort first by overlap and chunk rank before diversity-aware selection.
    candidates.sort(key=lambda c: (c.overlap, -c.chunk_rank), reverse=True)
    max_sentences = 3 if len(retrieved) >= 3 else 2
    best = _select_diverse_evidence(keys, candidates[:12], max_sentences=max_sentences)

    if not best:
        fallback = retrieved[0].text[:280].strip()
        return f"Based on retrieved context: {fallback} [source: {retrieved[0].chunk_id}]"

    stitched = " ".join(f"{item.sentence}. [source: {item.chunk_id}]" for item in best)
    return f"Synthesis: {stitched}"

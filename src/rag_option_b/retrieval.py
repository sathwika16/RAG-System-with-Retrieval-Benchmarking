from __future__ import annotations

import math
import re
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from .embeddings import Embedder
from .models import Chunk, RetrievedChunk


_TOKEN_RE = re.compile(r"[A-Za-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return [tok.lower() for tok in _TOKEN_RE.findall(text)]


class BM25Index:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(c.text) for c in chunks]
        self.doc_len = [len(toks) for toks in self.doc_tokens]
        self.avg_doc_len = sum(self.doc_len) / max(1, len(self.doc_len))

        self.term_df: dict[str, int] = {}
        self.term_tf_by_doc: list[dict[str, int]] = []

        for toks in self.doc_tokens:
            tf: dict[str, int] = {}
            for tok in toks:
                tf[tok] = tf.get(tok, 0) + 1
            self.term_tf_by_doc.append(tf)
            for term in tf:
                self.term_df[term] = self.term_df.get(term, 0) + 1

        self.num_docs = len(chunks)

    def _idf(self, term: str) -> float:
        df = self.term_df.get(term, 0)
        return math.log((self.num_docs - df + 0.5) / (df + 0.5) + 1.0)

    def score(self, query: str) -> np.ndarray:
        q_terms = _tokenize(query)
        scores = np.zeros(self.num_docs, dtype=float)

        for i, tf in enumerate(self.term_tf_by_doc):
            dl = self.doc_len[i]
            denom_norm = self.k1 * (1.0 - self.b + self.b * dl / max(1e-9, self.avg_doc_len))
            score = 0.0
            for term in q_terms:
                f = tf.get(term, 0)
                if f == 0:
                    continue
                idf = self._idf(term)
                score += idf * ((f * (self.k1 + 1.0)) / (f + denom_norm))
            scores[i] = score

        return scores


class VectorIndex:
    def __init__(self, chunks: list[Chunk], embedder: Embedder) -> None:
        self.chunks = chunks
        self.embedder = embedder
        self.matrix = embedder.fit_transform([c.text for c in chunks])

    def search(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        query_vec = self.embedder.transform([query])
        sims = cosine_similarity(query_vec, self.matrix)[0]
        top_idx = np.argsort(-sims)[:top_k]
        return [
            RetrievedChunk(
                chunk_id=self.chunks[i].chunk_id,
                doc_id=self.chunks[i].doc_id,
                text=self.chunks[i].text,
                score=float(sims[i]),
            )
            for i in top_idx
        ]


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        embedder: Embedder,
        alpha: float = 0.7,
    ) -> None:
        self.chunks = chunks
        self.vector_index = VectorIndex(chunks=chunks, embedder=embedder)
        self.bm25_index = BM25Index(chunks=chunks)
        self.alpha = alpha

    @staticmethod
    def _minmax(values: np.ndarray) -> np.ndarray:
        vmin = float(np.min(values))
        vmax = float(np.max(values))
        if abs(vmax - vmin) < 1e-12:
            return np.zeros_like(values)
        return (values - vmin) / (vmax - vmin)

    def _rerank_scores(self, query: str, candidates: list[RetrievedChunk]) -> list[RetrievedChunk]:
        query_terms = set(_tokenize(query))
        rescored: list[RetrievedChunk] = []

        for item in candidates:
            chunk_terms = set(_tokenize(item.text))
            overlap = len(query_terms.intersection(chunk_terms))
            density = overlap / max(1, len(query_terms))
            new_score = 0.8 * item.score + 0.2 * density
            rescored.append(
                RetrievedChunk(
                    chunk_id=item.chunk_id,
                    doc_id=item.doc_id,
                    text=item.text,
                    score=new_score,
                )
            )

        rescored.sort(key=lambda x: x.score, reverse=True)
        return rescored

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "vector",
        rerank: bool = False,
        rerank_pool_size: int = 12,
    ) -> list[RetrievedChunk]:
        query_vec = self.vector_index.embedder.transform([query])
        vec_scores = cosine_similarity(query_vec, self.vector_index.matrix)[0]

        if mode == "vector":
            combined = vec_scores
        elif mode == "hybrid":
            bm25_scores = self.bm25_index.score(query)
            vec_norm = self._minmax(vec_scores)
            bm25_norm = self._minmax(bm25_scores)
            combined = self.alpha * vec_norm + (1.0 - self.alpha) * bm25_norm
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

        pool_k = max(top_k, rerank_pool_size if rerank else top_k)
        top_idx = np.argsort(-combined)[:pool_k]
        candidates = [
            RetrievedChunk(
                chunk_id=self.chunks[i].chunk_id,
                doc_id=self.chunks[i].doc_id,
                text=self.chunks[i].text,
                score=float(combined[i]),
            )
            for i in top_idx
        ]

        if rerank:
            candidates = self._rerank_scores(query, candidates)

        return candidates[:top_k]

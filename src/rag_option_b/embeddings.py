from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer


class Embedder(ABC):
    name: str

    @abstractmethod
    def fit_transform(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    @abstractmethod
    def transform(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class TfidfEmbedder(Embedder):
    name = "tfidf"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", min_df=1)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.fit_transform(texts).toarray()

    def transform(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()


class HashingSvdEmbedder(Embedder):
    name = "hashing_svd"

    def __init__(self, n_features: int = 4096, n_components: int = 256) -> None:
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            stop_words="english",
            ngram_range=(1, 2),
            norm="l2",
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        self._is_fitted = False

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        sparse = self.vectorizer.transform(texts)
        dense = self.svd.fit_transform(sparse)
        self._is_fitted = True
        return dense

    def transform(self, texts: list[str]) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("HashingSvdEmbedder must be fit before calling transform")
        sparse = self.vectorizer.transform(texts)
        return self.svd.transform(sparse)


def build_embedder(name: str) -> Embedder:
    if name == "tfidf":
        return TfidfEmbedder()
    if name == "hashing_svd":
        return HashingSvdEmbedder()
    raise ValueError(f"Unknown embedding model: {name}")

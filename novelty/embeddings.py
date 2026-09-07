"""Pluggable embedding backends.

Two backends ship by default:

* ``SpecterBackend``  — SPECTER/SPECTER2 sentence-transformer, purpose-built for
  scientific text. Best quality for the research-idea domain. Requires
  ``sentence-transformers`` + ``torch`` and a one-time model download.

* ``TfidfBackend``    — a dependency-free TF-IDF backend that needs no model
  download and runs anywhere (CI, air-gapped boxes, this repo's offline demo).
  Lower fidelity, but keeps the whole pipeline runnable and testable.

Both return **L2-normalized** float32 vectors, so cosine similarity is just a
dot product. Swap backends without touching the scorers.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterable, List, Sequence

import numpy as np


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    if mat.ndim == 1:
        mat = mat[None, :]
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    return mat / norms


class EmbeddingBackend(ABC):
    """Encode text into normalized vectors.

    Some backends (TF-IDF) need to see a representative text set before they can
    encode; call :meth:`fit` first. Backends that don't need fitting (SPECTER)
    treat :meth:`fit` as a no-op.
    """

    name: str = "base"
    dim: int = 0

    def fit(self, texts: Sequence[str]) -> "EmbeddingBackend":  # noqa: D401
        """Optional vocabulary/model fitting. Default: no-op."""
        return self

    @abstractmethod
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) L2-normalized float32 array."""

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]


class SpecterBackend(EmbeddingBackend):
    """SPECTER / SPECTER2 scientific-document embeddings.

    Defaults to ``allenai-specter`` which is available as a plain
    sentence-transformers model (no adapter juggling). Pass
    ``model_name="allenai/specter2_base"`` if you have the specter2 stack set up.
    """

    def __init__(self, model_name: str = "allenai-specter", device: str | None = None):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - environment dependent
            raise ImportError(
                "SpecterBackend needs sentence-transformers + torch. Install with "
                "`pip install sentence-transformers torch`, or use backend='tfidf'."
            ) from e
        self.name = f"specter:{model_name}"
        self._model = SentenceTransformer(model_name, device=device)
        self.dim = int(self._model.get_sentence_embedding_dimension())

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), convert_to_numpy=True, show_progress_bar=False,
            normalize_embeddings=False, batch_size=32,
        )
        return _l2_normalize(vecs)


class TfidfBackend(EmbeddingBackend):
    """Dependency-free fallback: TF-IDF over word n-grams, L2-normalized.

    Must be :meth:`fit` on a representative corpus before use. Deterministic and
    fast; good enough to exercise and unit-test the full pipeline offline.
    """

    def __init__(self, max_features: int = 4096, ngram_range=(1, 2), min_df: int = 1):
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.name = "tfidf"
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, texts: Sequence[str]) -> "TfidfBackend":
        self._vectorizer.fit(list(texts))
        self.dim = len(self._vectorizer.vocabulary_)
        self._fitted = True
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfBackend.fit(corpus_texts) must be called first.")
        mat = self._vectorizer.transform(list(texts)).astype(np.float32).toarray()
        return _l2_normalize(mat)


def get_backend(name: str = "tfidf", **kwargs) -> EmbeddingBackend:
    """Factory. ``name`` in {"tfidf", "specter"}."""
    name = name.lower()
    if name == "tfidf":
        return TfidfBackend(**kwargs)
    if name in ("specter", "specter2"):
        return SpecterBackend(**kwargs)
    raise ValueError(f"Unknown embedding backend: {name!r}")

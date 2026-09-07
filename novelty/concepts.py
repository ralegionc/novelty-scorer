"""Concept / keyphrase extraction for axis 2 (combinatorial novelty).

Turns a piece of text into a small set of normalized concept phrases. Uses YAKE
when available (unsupervised, language-aware, no model download) and falls back
to a scikit-learn TF-IDF n-gram extractor otherwise, so this never hard-requires
an optional dependency.
"""
from __future__ import annotations

import re
from typing import List, Sequence

_WS = re.compile(r"\s+")


def normalize_concept(phrase: str) -> str:
    return _WS.sub(" ", phrase.strip().lower())


class ConceptExtractor:
    def __init__(self, top_k: int = 8, ngram_max: int = 3):
        self.top_k = top_k
        self.ngram_max = ngram_max
        self._yake = None
        try:
            import yake  # type: ignore

            self._yake = yake.KeywordExtractor(n=ngram_max, top=top_k * 2, dedupLim=0.8)
        except Exception:
            self._yake = None

    # ---- public API -------------------------------------------------------
    def extract(self, text: str) -> List[str]:
        if self._yake is not None:
            phrases = [kw for kw, _score in self._yake.extract_keywords(text)]
        else:
            phrases = self._sklearn_fallback(text)
        seen, out = set(), []
        for p in phrases:
            n = normalize_concept(p)
            if len(n) < 3 or n in seen:
                continue
            seen.add(n)
            out.append(n)
            if len(out) >= self.top_k:
                break
        return out

    # ---- fallback ---------------------------------------------------------
    def _sklearn_fallback(self, text: str) -> List[str]:
        from sklearn.feature_extraction.text import TfidfVectorizer

        try:
            vec = TfidfVectorizer(
                ngram_range=(1, self.ngram_max), stop_words="english", sublinear_tf=True
            )
            mat = vec.fit_transform([text])
        except ValueError:
            return []
        scores = mat.toarray().ravel()
        terms = vec.get_feature_names_out()
        order = scores.argsort()[::-1]
        return [terms[i] for i in order[: self.top_k * 2]]

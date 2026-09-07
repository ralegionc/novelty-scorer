"""Axis 1 — retrieval novelty (novelty vs. the world).

How far is this idea from everything that already exists? Embed the idea, find
its nearest neighbors in the reference corpus, and score novelty as the distance
to the *closest* prior work:

    novelty = 1 - max_cosine_similarity_to_any_neighbor

This is the most defensible axis: it is grounded in a real external reference set
rather than the model's own judgment. Low max-similarity (nothing close exists)
=> high novelty.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

from .corpus import Corpus, Document


@dataclass
class RetrievalNovelty:
    score: float                      # 0..1, higher = more novel (calibrated if enabled)
    raw_score: float                  # uncalibrated 1 - max_sim
    max_similarity: float             # cosine sim to closest prior work
    mean_topk_similarity: float       # avg sim across the k neighbors
    calibrated: bool
    neighbors: List[Tuple[Document, float]]

    def summary(self) -> str:
        top = self.neighbors[0][0].title if self.neighbors else "—"
        tag = "calibrated" if self.calibrated else "raw"
        return (
            f"axis1 retrieval novelty = {self.score:.3f} [{tag}] "
            f"(closest prior work sim={self.max_similarity:.3f}: \"{top[:70]}\")"
        )


def score_retrieval_novelty(
    idea: str, corpus: Corpus, k: int = 5, calibrate: bool = True
) -> RetrievalNovelty:
    vec = corpus.backend.encode_one(idea)
    neighbors = corpus.nearest(vec, k=k)
    sims = [s for _, s in neighbors]
    max_sim = max(sims) if sims else 0.0
    mean_sim = sum(sims) / len(sims) if sims else 0.0

    raw_score = max(0.0, min(1.0, 1.0 - max_sim))

    calibrated = False
    score = raw_score
    if calibrate:
        # Standardize the idea's closest-match similarity against the corpus's own
        # nearest-neighbour similarity distribution, then map through the Gaussian
        # CDF. This is monotonic in max_sim, so it never changes the ranking — it
        # only rescales, recovering dynamic range when a space (e.g. SPECTER) packs
        # everything into a narrow high-similarity band. z>0 => idea is more
        # isolated than a typical corpus paper => more novel.
        try:
            ref = corpus.reference_nn_sims()
            sd = float(ref.std())
            if ref.size and sd > 1e-9:
                z = (float(ref.mean()) - max_sim) / sd
                score = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
                calibrated = True
        except Exception:
            pass  # fall back to raw if no embedding index is available

    return RetrievalNovelty(
        score=score,
        raw_score=raw_score,
        max_similarity=max_sim,
        mean_topk_similarity=mean_sim,
        calibrated=calibrated,
        neighbors=neighbors,
    )

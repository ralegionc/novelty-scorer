"""Axis 3 — self-diversity novelty (novelty vs. the model's own defaults).

Sample the same prompt N times at temperature, embed the outputs, and cluster
them. An idea sitting in a large, common cluster means the model is mode-
collapsing onto a few "default" answers; an idea alone in a rare/singleton
cluster is novel *relative to the model's own tendencies*.

This is distinct from axes 1–2: it characterizes model behavior (is it diverse
or repetitive?) rather than novelty against the outside world. Useful for
comparing models, temperatures, or prompting strategies.

    sample rarity = 1 - (cluster_size - 1) / (N - 1)     # singleton => 1
    self-diversity(prompt) = mean sample rarity          # low => mode collapse

Clustering uses HDBSCAN when installed (density-based, auto cluster count, noise
points count as maximally novel) and falls back to k-means otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .embeddings import EmbeddingBackend, get_backend


@dataclass
class SelfDiversity:
    self_diversity: float             # aggregate 0..1, higher = more diverse model
    per_sample_rarity: List[float]
    labels: List[int]
    n_clusters: int
    singleton_fraction: float
    target_score: Optional[float] = None   # rarity of a specific idea, if requested
    target_index: Optional[int] = None
    note: str = ""

    def summary(self) -> str:
        base = (
            f"axis3 self-diversity = {self.self_diversity:.3f} "
            f"({self.n_clusters} clusters over {len(self.labels)} samples, "
            f"singleton frac={self.singleton_fraction:.2f})"
        )
        if self.target_score is not None:
            base += f"; this idea's rarity = {self.target_score:.3f}"
        return base


def _cluster(emb: np.ndarray, min_cluster_size: int = 2) -> np.ndarray:
    n = len(emb)
    # Try HDBSCAN (density-based, cosine via precomputed distances).
    try:
        import hdbscan  # type: ignore

        dist = np.clip(1.0 - emb @ emb.T, 0.0, 2.0).astype("float64")
        np.fill_diagonal(dist, 0.0)
        clusterer = hdbscan.HDBSCAN(
            min_cluster_size=max(2, min_cluster_size), metric="precomputed"
        )
        labels = clusterer.fit_predict(dist)
        # On small pools HDBSCAN often labels everything noise (-1), which carries
        # no diversity signal. Fall back to k-means when it finds no structure.
        if n >= 4 and np.all(labels == -1):
            raise RuntimeError("hdbscan found no clusters; using k-means")
        return labels
    except Exception:
        pass
    # Fallback: k-means with a heuristic k.
    from sklearn.cluster import KMeans

    k = max(1, min(n, int(round(np.sqrt(n / 2.0))) or 1))
    if k == 1 or n < 3:
        return np.zeros(n, dtype=int)
    return KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(emb)


def _rarity_from_labels(labels: np.ndarray) -> np.ndarray:
    n = len(labels)
    rarity = np.zeros(n, dtype=float)
    for i, lab in enumerate(labels):
        if lab == -1:  # HDBSCAN noise => maximally novel
            rarity[i] = 1.0
            continue
        size = int(np.sum(labels == lab))
        rarity[i] = 1.0 - (size - 1) / (n - 1) if n > 1 else 1.0
    return rarity


def score_self_diversity(
    samples: List[str],
    backend: Optional[EmbeddingBackend] = None,
    target_index: Optional[int] = None,
    min_cluster_size: int = 2,
) -> SelfDiversity:
    """Cluster N sampled outputs and score diversity / a target sample's rarity."""
    if len(samples) < 2:
        return SelfDiversity(
            self_diversity=1.0, per_sample_rarity=[1.0] * len(samples),
            labels=[0] * len(samples), n_clusters=len(samples),
            singleton_fraction=1.0, note="need >=2 samples for a meaningful signal",
        )
    backend = backend or get_backend("tfidf")
    backend.fit(samples)
    emb = backend.encode(samples)
    labels = _cluster(emb, min_cluster_size=min_cluster_size)
    rarity = _rarity_from_labels(labels)

    real = [l for l in labels if l != -1]
    n_clusters = len(set(real)) + int(np.sum(labels == -1))  # noise pts as own clusters
    sizes = {l: int(np.sum(labels == l)) for l in set(labels)}
    singletons = sum(1 for l in labels if l == -1 or sizes[l] == 1)

    return SelfDiversity(
        self_diversity=float(np.mean(rarity)),
        per_sample_rarity=[float(x) for x in rarity],
        labels=[int(x) for x in labels],
        n_clusters=int(n_clusters),
        singleton_fraction=float(singletons / len(labels)),
        target_score=float(rarity[target_index]) if target_index is not None else None,
        target_index=target_index,
    )


def score_idea_self_diversity(
    idea: str, samples: List[str], backend: Optional[EmbeddingBackend] = None,
) -> SelfDiversity:
    """Rarity of ``idea`` among the model's own sampled outputs (idea included)."""
    pool = [idea] + list(samples)
    return score_self_diversity(pool, backend=backend, target_index=0)

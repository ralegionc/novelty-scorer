"""Orchestrator — triangulate the three novelty axes into one report.

    from novelty import NoveltyScorer
    from novelty.corpus import Corpus

    scorer = NoveltyScorer(Corpus.load_seed(), backend="tfidf")
    report = scorer.score(
        "conformal prediction for calibrating LLM agent tool-use",
        self_samples=[...],   # optional: N sampled outputs for axis 3
    )
    print(report.summary())

The composite deliberately combines only the two *world-facing* axes (retrieval
+ combinatorial) by default. Axis 3 measures the model's own repetitiveness, a
different construct, so it is reported alongside but kept out of the composite
unless you opt in with ``include_self_in_composite=True``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Union

from .axis1_retrieval import RetrievalNovelty, score_retrieval_novelty
from .axis2_combinatorial import CombinatorialModel, CombinatorialNovelty
from .axis3_self_diversity import SelfDiversity, score_idea_self_diversity
from .concepts import ConceptExtractor
from .corpus import Corpus
from .embeddings import EmbeddingBackend, get_backend

DEFAULT_WEIGHTS = {"retrieval": 0.5, "combinatorial": 0.5}


@dataclass
class NoveltyReport:
    idea: str
    composite: float
    retrieval: RetrievalNovelty
    combinatorial: CombinatorialNovelty
    self_diversity: Optional[SelfDiversity] = None
    weights: Optional[Dict[str, float]] = None

    def as_dict(self) -> dict:
        d = {
            "idea": self.idea,
            "composite": self.composite,
            "axis1_retrieval": self.retrieval.score,
            "axis1_max_similarity": self.retrieval.max_similarity,
            "axis2_combinatorial": self.combinatorial.score,
        }
        if self.self_diversity is not None:
            d["axis3_self_diversity"] = self.self_diversity.self_diversity
            d["axis3_idea_rarity"] = self.self_diversity.target_score
        return d

    def summary(self) -> str:
        lines = [
            f"idea: {self.idea}",
            f"  composite novelty = {self.composite:.3f}",
            "  " + self.retrieval.summary(),
            "  " + self.combinatorial.summary(),
        ]
        if self.self_diversity is not None:
            lines.append("  " + self.self_diversity.summary())
        return "\n".join(lines)


class NoveltyScorer:
    def __init__(
        self,
        corpus: Corpus,
        backend: Union[str, EmbeddingBackend] = "tfidf",
        weights: Optional[Dict[str, float]] = None,
        concept_extractor: Optional[ConceptExtractor] = None,
        include_self_in_composite: bool = False,
        cache_path: Optional[str] = None,
        use_cache: bool = True,
        calibrate: Optional[bool] = None,
        verbose: bool = False,
    ):
        self.corpus = corpus
        self.backend = get_backend(backend) if isinstance(backend, str) else backend
        self.weights = dict(weights or DEFAULT_WEIGHTS)
        self.include_self_in_composite = include_self_in_composite
        # Auto-calibrate axis 1 for embedding spaces that pack everything into a
        # narrow high-similarity band (SPECTER); leave the naturally-spread TF-IDF
        # scores raw. Pass calibrate=True/False to override.
        self.calibrate = (
            self.backend.name.startswith("specter") if calibrate is None else calibrate
        )

        # Build the reference index (cached) and the co-occurrence model once.
        self.corpus.build_index(
            self.backend, cache_path=cache_path, use_cache=use_cache, verbose=verbose
        )
        self.combinatorial = CombinatorialModel(concept_extractor).fit(self.corpus)

    # ---- scoring ----------------------------------------------------------
    def score(self, idea: str, self_samples: Optional[List[str]] = None) -> NoveltyReport:
        a1 = score_retrieval_novelty(idea, self.corpus, calibrate=self.calibrate)
        a2 = self.combinatorial.score(idea)

        a3: Optional[SelfDiversity] = None
        if self_samples:
            a3 = score_idea_self_diversity(idea, self_samples, backend=self._axis3_backend())

        parts = {"retrieval": a1.score, "combinatorial": a2.score}
        if a3 is not None and self.include_self_in_composite and a3.target_score is not None:
            parts["self_diversity"] = a3.target_score
        composite = self._weighted(parts)

        return NoveltyReport(
            idea=idea, composite=composite, retrieval=a1, combinatorial=a2,
            self_diversity=a3, weights=self.weights,
        )

    def score_many(
        self, ideas: List[str], self_samples: Optional[List[str]] = None
    ) -> List[NoveltyReport]:
        return [self.score(i, self_samples=self_samples) for i in ideas]

    def self_diversity(self, samples: List[str]) -> SelfDiversity:
        """Axis 3 over a set of same-prompt re-samples (model-behaviour metric)."""
        from .axis3_self_diversity import score_self_diversity

        return score_self_diversity(samples, backend=self._axis3_backend())

    # ---- helpers ----------------------------------------------------------
    def _axis3_backend(self) -> EmbeddingBackend:
        # TF-IDF fits its vocabulary on the input, so reusing the corpus-fit
        # backend would clobber the index. Give axis 3 its own TF-IDF instance;
        # SPECTER needs no fit so it can be shared safely.
        if self.backend.name.startswith("specter"):
            return self.backend
        return get_backend("tfidf")

    def _weighted(self, parts: Dict[str, float]) -> float:
        num = sum(self.weights.get(k, 0.0) * v for k, v in parts.items())
        den = sum(self.weights.get(k, 0.0) for k in parts)
        return float(num / den) if den > 0 else float(sum(parts.values()) / len(parts))

"""Axis 2 — combinatorial novelty (novelty of the recombination).

Most "new" ideas are familiar concepts combined in an unfamiliar way. We build a
concept co-occurrence model from the reference corpus, then score a new idea by
how rarely *its* concept pairs have appeared together historically.

This rewards ideas like "conformal prediction for LLM agents": each concept is
well established, but the pairing is rare — exactly the signal axis 1 (pure
distance) can miss when both concepts are individually common.

Per pair (a, b) with document frequencies df(a), df(b), joint count cooc(a,b),
and corpus size N:

    association  = cooc / min(df(a), df(b))          # P(b|a-ish), in [0,1]
    pair_novelty = 1 - association                    # never together => 1
    PMI          = log2( P(a,b) / (P(a)P(b)) )         # reported for interpretation

The idea score is the establishedness-weighted mean of pair_novelty over pairs
whose *both* concepts are known to the corpus — so we measure recombination of
known ideas, not merely the presence of unknown terms (that's axis 1's job).
"""
from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, List, Tuple

from .concepts import ConceptExtractor
from .corpus import Corpus


@dataclass
class PairDetail:
    a: str
    b: str
    cooc: int
    df_a: int
    df_b: int
    pmi: float
    pair_novelty: float


@dataclass
class CombinatorialNovelty:
    score: float
    concepts: List[str]
    known_concepts: List[str]
    unseen_concepts: List[str]
    pairs: List[PairDetail] = field(default_factory=list)
    note: str = ""

    def summary(self) -> str:
        if self.pairs:
            top = max(self.pairs, key=lambda p: p.pair_novelty)
            detail = f"rarest pairing: \"{top.a}\" + \"{top.b}\" (cooc={top.cooc})"
        else:
            detail = self.note or "no known concept pairs"
        return f"axis2 combinatorial novelty = {self.score:.3f} ({detail})"


class CombinatorialModel:
    """Concept co-occurrence statistics mined from the corpus (fit once, reuse).

    ``match_threshold`` controls semantic concept canonicalization: an idea's
    concept is mapped to the nearest corpus concept in embedding space when their
    cosine similarity is at least the threshold, so paraphrases ("LLM agent" vs
    "language model agent") share co-occurrence statistics instead of being
    treated as unseen. Set to 1.0 to require exact string matches.
    """

    def __init__(self, extractor: ConceptExtractor | None = None, match_threshold: float = 0.6):
        self.extractor = extractor or ConceptExtractor()
        self.match_threshold = match_threshold
        self.n_docs = 0
        self.df: Dict[str, int] = defaultdict(int)
        self.cooc: Dict[Tuple[str, str], int] = defaultdict(int)
        self._concept_list: List[str] = []
        self._concept_emb = None
        self._backend = None

    def fit(self, corpus: Corpus) -> "CombinatorialModel":
        self.n_docs = len(corpus)
        for doc in corpus.documents:
            concepts = set(self.extractor.extract(doc.text))
            for c in concepts:
                self.df[c] += 1
            for a, b in combinations(sorted(concepts), 2):
                self.cooc[(a, b)] += 1
        # Pre-embed the corpus concept vocabulary for semantic canonicalization.
        self._concept_list = list(self.df.keys())
        try:
            self._backend = corpus.backend
            if self._concept_list:
                self._concept_emb = self._backend.encode(self._concept_list)
        except Exception:
            self._concept_emb = None  # exact-match only if no backend available
        return self

    def _canonicalize(self, concept: str) -> str | None:
        """Map an idea concept to a known corpus concept, or None if unseen."""
        if self.df.get(concept, 0) > 0:
            return concept  # exact match fast path
        if self._concept_emb is None or not self._concept_list:
            return None
        import numpy as np

        vec = self._backend.encode_one(concept)
        sims = self._concept_emb @ np.asarray(vec, dtype="float32").ravel()
        j = int(sims.argmax())
        return self._concept_list[j] if float(sims[j]) >= self.match_threshold else None

    def _pair(self, a: str, b: str) -> Tuple[int, int, int]:
        key = (a, b) if a < b else (b, a)
        return self.cooc.get(key, 0), self.df.get(a, 0), self.df.get(b, 0)

    def score(self, idea: str) -> CombinatorialNovelty:
        raw_concepts = self.extractor.extract(idea)
        # Canonicalize to corpus vocabulary (semantic match), dedup, keep order.
        known, seen_canon, unseen = [], set(), []
        for c in raw_concepts:
            canon = self._canonicalize(c)
            if canon is None:
                unseen.append(c)
            elif canon not in seen_canon:
                seen_canon.add(canon)
                known.append(canon)
        concepts = raw_concepts

        if len(known) < 2:
            return CombinatorialNovelty(
                score=0.5,  # undefined recombination signal -> neutral prior
                concepts=concepts,
                known_concepts=known,
                unseen_concepts=unseen,
                note="fewer than 2 concepts known to corpus; axis2 undefined "
                "(see axis1 for pure-distance novelty of unseen concepts)",
            )

        details: List[PairDetail] = []
        num, den = 0.0, 0.0
        N = max(self.n_docs, 1)
        for a, b in combinations(known, 2):
            cooc, df_a, df_b = self._pair(a, b)
            assoc = cooc / min(df_a, df_b) if min(df_a, df_b) > 0 else 0.0
            pair_novelty = 1.0 - assoc
            p_a, p_b = df_a / N, df_b / N
            p_ab = cooc / N
            pmi = math.log2(p_ab / (p_a * p_b)) if p_ab > 0 else float("-inf")
            weight = min(df_a, df_b)  # establishedness: rare-cooc of common concepts counts most
            num += weight * pair_novelty
            den += weight
            details.append(PairDetail(a, b, cooc, df_a, df_b, pmi, pair_novelty))

        score = num / den if den > 0 else 0.5
        details.sort(key=lambda p: p.pair_novelty, reverse=True)
        return CombinatorialNovelty(
            score=float(score),
            concepts=concepts,
            known_concepts=known,
            unseen_concepts=unseen,
            pairs=details,
        )

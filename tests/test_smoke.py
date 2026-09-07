"""Fast end-to-end sanity checks (offline TF-IDF backend, no downloads).

Run:  python -m pytest tests/ -q      (or)      python tests/test_smoke.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from novelty import NoveltyScorer
from novelty.corpus import Corpus
from novelty.validation import krippendorff_alpha, read_ratings_csv, validate_scores

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _scorer():
    return NoveltyScorer(Corpus.load_seed(), backend="tfidf")


def test_scores_in_unit_interval():
    rep = _scorer().score("a graph neural network for molecular property prediction")
    for v in (rep.composite, rep.retrieval.score, rep.combinatorial.score):
        assert 0.0 <= v <= 1.0


def test_in_corpus_idea_is_less_novel_than_recombination():
    s = _scorer()
    obvious = s.score("model the full return distribution in RL with quantile regression")
    novel = s.score(
        "use citation-graph message passing to learn document embeddings, then run "
        "conformal out-of-distribution detection on paper claims"
    )
    assert novel.retrieval.score > obvious.retrieval.score


def test_axis3_singleton_is_more_novel():
    s = _scorer()
    samples = ["cats are nice"] * 5 + ["a wholly unrelated quantum chemistry idea"]
    rep = s.score("a wholly unrelated quantum chemistry idea", self_samples=samples)
    assert rep.self_diversity is not None
    assert rep.self_diversity.target_score >= 0.5  # the odd-one-out is rare


def test_krippendorff_alpha_perfect_agreement():
    import numpy as np

    mat = np.array([[1, 2, 3, 4], [1, 2, 3, 4]], dtype=float)
    assert abs(krippendorff_alpha(mat, level="ordinal") - 1.0) < 1e-9


def test_validation_harness_runs():
    s = _scorer()
    import json

    with open(os.path.join(HERE, "data", "sample_ideas.json")) as f:
        ideas = json.load(f)
    auto = {"axis1": {}, "composite": {}}
    for it in ideas:
        r = s.score(it["text"])
        auto["axis1"][it["id"]] = r.retrieval.score
        auto["composite"][it["id"]] = r.composite
    res = validate_scores(auto, os.path.join(HERE, "data", "ratings_template.csv"))
    assert -1.0 <= res.krippendorff_alpha <= 1.0
    assert res.n_raters == 3


def test_calibration_preserves_ranking():
    # Calibration is a monotonic rescaling of (1 - max_sim), so it must not change
    # the ranking of ideas relative to the raw score.
    import numpy as np

    from novelty.axis1_retrieval import score_retrieval_novelty

    s = _scorer()
    ideas = [
        "temperature scaling to calibrate a neural network",
        "citation-graph message passing plus conformal OOD detection on papers",
        "distributional RL with quantile regression",
    ]
    raw = [score_retrieval_novelty(i, s.corpus, calibrate=False).score for i in ideas]
    cal = [score_retrieval_novelty(i, s.corpus, calibrate=True).score for i in ideas]
    assert list(np.argsort(raw)) == list(np.argsort(cal))


def test_self_diversity_detects_mode_collapse():
    s = _scorer()
    dup = "use retrieval augmented generation to reduce chatbot hallucinations"
    samples = [dup, dup + ".", dup + " today", dup + " reliably",
               "an unrelated idea about protein folding simulation"]
    div = s.self_diversity(samples)
    # The lone outlier should be rarer than the near-duplicate cluster.
    assert div.per_sample_rarity[-1] > min(div.per_sample_rarity[:4])


def test_embedding_cache_roundtrip(tmp_path=None):
    import tempfile

    import numpy as np
    from novelty.embeddings import get_backend

    d = tempfile.mkdtemp()
    cache = os.path.join(d, "c.embcache.npz")

    c1 = Corpus.load_seed()
    c1.build_index(get_backend("tfidf"), cache_path=cache)
    assert os.path.exists(cache)               # cold run writes the cache
    emb1 = c1.embeddings.copy()

    c2 = Corpus.load_seed()
    c2.build_index(get_backend("tfidf"), cache_path=cache)  # warm run reads it
    assert np.allclose(emb1, c2.embeddings)    # identical embeddings from cache


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\n{len(fns)} smoke tests passed.")

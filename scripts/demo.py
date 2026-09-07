"""End-to-end demo: score sample ideas on all three axes, then validate against
human ratings via the CAT harness.

    python scripts/demo.py                      # offline TF-IDF backend + seed corpus
    python scripts/demo.py --backend specter    # SPECTER embeddings (needs downloads)
    python scripts/demo.py --corpus data/corpus_research.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from novelty import NoveltyScorer                       # noqa: E402
from novelty.corpus import Corpus                        # noqa: E402
from novelty.validation import validate_scores           # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend", default="tfidf", choices=["tfidf", "specter"])
    ap.add_argument("--corpus", default=os.path.join(HERE, "data", "seed_corpus.json"))
    ap.add_argument("--ideas", default=os.path.join(HERE, "data", "sample_ideas.json"))
    ap.add_argument("--ratings", default=os.path.join(HERE, "data", "ratings_template.csv"))
    ap.add_argument("--no-cache", action="store_true", help="always recompute embeddings")
    args = ap.parse_args()

    corpus = Corpus.load_seed(path=args.corpus)
    print(f"Corpus: {len(corpus)} documents | backend: {args.backend}")
    # Embeddings are cached next to the corpus file; first run computes them,
    # later runs load in seconds. Pass --no-cache to always recompute.
    scorer = NoveltyScorer(
        corpus, backend=args.backend, use_cache=not args.no_cache, verbose=True
    )
    print()

    ideas = load_json(args.ideas)

    # Axes 1 & 2 are the world-facing novelty signal (idea vs. the literature).
    print("=" * 78)
    print("PER-IDEA NOVELTY  (axis 1 retrieval + axis 2 combinatorial -> composite)")
    print("=" * 78)
    auto = {"axis1_retrieval": {}, "axis2_combinatorial": {}, "composite": {}}
    for it in ideas:
        rep = scorer.score(it["text"])          # no self_samples: axes 1 & 2 only
        print(f"\n[{it['id']}] {it['text'][:88]}")
        print("   " + rep.summary().replace("\n", "\n   "))
        auto["axis1_retrieval"][it["id"]] = rep.retrieval.score
        auto["axis2_combinatorial"][it["id"]] = rep.combinatorial.score
        auto["composite"][it["id"]] = rep.composite

    print("\n" + "=" * 78)
    print("VALIDATION vs. HUMAN CONSENSUS (Consensual Assessment Technique)")
    print("=" * 78)
    result = validate_scores(auto, args.ratings)
    print(result.summary())
    print(
        "\nNote: the shipped ratings are a tiny illustrative sample. Collect real "
        "multi-rater judgments to make these correlations meaningful."
    )

    # Axis 3 is a *different construct*: it needs N re-samples of the SAME prompt,
    # not distinct ideas. Here we demonstrate it on a controlled pool where the
    # model has mostly mode-collapsed onto one answer, plus two outliers.
    print("\n" + "=" * 78)
    print("AXIS 3 DEMONSTRATION — self-diversity / mode-collapse detection")
    print("=" * 78)
    print("Simulated re-samples of one prompt (5 near-duplicates + 2 outliers):")
    samples = [
        "Use retrieval-augmented generation to reduce hallucinations in a chatbot.",
        "Use retrieval-augmented generation to reduce hallucinations in the chatbot.",
        "Use retrieval augmented generation to reduce hallucinations in a chatbot.",
        "Use retrieval-augmented generation to reduce chatbot hallucinations.",
        "Reduce hallucinations in a chatbot using retrieval-augmented generation.",
        "Detect hallucinations by measuring semantic entropy across sampled answers.",
        "Fine-tune the model on a verified-facts dataset to curb hallucination.",
    ]
    div = scorer.self_diversity(samples)
    print("   " + div.summary())
    for s, r, lab in zip(samples, div.per_sample_rarity, div.labels):
        flag = "OUTLIER" if r >= 0.7 else "common "
        print(f"   [{flag} rarity={r:.2f} cluster={lab:>2}] {s[:60]}")
    print("\nLow rarity on the 5 paraphrases = the model defaulted to one idea; the")
    print("2 distinct answers score as rare. Feed real generations here in practice.")


if __name__ == "__main__":
    main()

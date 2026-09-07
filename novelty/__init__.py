"""novelty — a triangulated novelty/uniqueness scorer for LLM-generated ideas.

Three complementary axes of "unique":

    axis 1  retrieval novelty      how far from everything that already exists
    axis 2  combinatorial novelty  how unusual the *pairing* of concepts is
    axis 3  self-diversity         how far from the model's own default outputs

Plus a validation harness (Consensual Assessment Technique) to correlate the
automated scores against human novelty judgments.

Typical use:

    from novelty import NoveltyScorer
    from novelty.corpus import Corpus

    corpus = Corpus.load_seed()                # bundled research-idea corpus
    scorer = NoveltyScorer(corpus, backend="tfidf")  # or "specter"
    report = scorer.score("conformal prediction for LLM agent tool-use")
    print(report.summary())
"""

from .scorer import NoveltyScorer, NoveltyReport  # noqa: F401

__all__ = ["NoveltyScorer", "NoveltyReport"]
__version__ = "0.1.0"

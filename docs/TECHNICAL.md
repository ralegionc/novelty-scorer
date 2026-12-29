# Novelty Scorer — a triangulated uniqueness metric for LLM-generated ideas: technical write-up

For a plain-language introduction, start with the [README](../README.md).

There is no single agreed-upon way to measure whether an idea is "unique," so this
project triangulates across **three different definitions of novelty** and
**validates them against human judgment** instead of trusting any one of them.

Domain: **research ideas** (reference set = scientific abstracts). The design is
modular, so the corpus and embedding backend can be swapped for patents,
startups, or other domains.

```
axis 1  retrieval novelty       how far the idea is from everything that exists
axis 2  combinatorial novelty   how unusual the *pairing* of its concepts is
axis 3  self-diversity novelty  how far it is from the model's own default outputs
   +    CAT validation          correlate all three against human novelty ratings
```

---

## The three axes

**Axis 1 — retrieval novelty (novelty vs. the world).** Embed the idea, find its
nearest neighbours in a reference corpus of real papers, and score
`novelty = 1 − max_cosine_similarity_to_any_neighbour`. Grounded in an external
reference set, so it is the most defensible axis. *(`novelty/axis1_retrieval.py`)*

**Axis 2 — combinatorial novelty (novelty of the recombination).** Most "new"
ideas are known concepts combined in an unfamiliar way. We mine a concept
co-occurrence model from the same corpus and score how rarely the idea's concept
pairs have appeared together. Idea concepts are **semantically canonicalized** to
the corpus vocabulary (nearest concept in embedding space) so paraphrases share
statistics. This catches ideas like *"conformal prediction for LLM agents"* where
each concept is common but the pairing is rare — a case axis 1 can miss.
*(`novelty/axis2_combinatorial.py`)*

**Axis 3 — self-diversity novelty (novelty vs. the model's own tendencies).**
Sample the same prompt N times at temperature, embed, and cluster the outputs. An
idea in a large, common cluster means the model is mode-collapsing; an idea alone
in a rare/singleton cluster is novel relative to the model's defaults. This
characterizes *model behaviour*, distinct from world-novelty. *(`novelty/axis3_self_diversity.py`)*

All scores are in `[0, 1]`, higher = more novel. The composite combines the two
world-facing axes (1 & 2) by default; axis 3 is reported alongside but kept out of
the composite unless you opt in, since it measures a different construct.

**Axis 1 calibration.** Dense embedding spaces like SPECTER place even loosely
related papers at high cosine similarity (0.8+), so a raw `1 − max_sim` crushes
every idea into a narrow low band. The scorer therefore standardizes an idea's
nearest-match similarity against the corpus's *own* nearest-neighbour similarity
distribution and maps it through a Gaussian CDF — a monotonic rescaling that
recovers dynamic range **without changing the ranking**. This auto-enables for
SPECTER and stays off for the naturally-spread TF-IDF backend; override with
`NoveltyScorer(..., calibrate=True/False)`. The raw score is always reported too.

## Validation — the part that makes it rigorous

`novelty/validation.py` implements the **Consensual Assessment Technique** (Amabile):

1. Several raters score a sample of ideas for novelty on a Likert scale
   (`data/ratings_template.csv`).
2. Check inter-rater reliability with **Krippendorff's ordinal alpha**. If raters
   don't agree there is no consensus to validate against.
3. Correlate each automated axis against the human consensus (Spearman, Pearson,
   R²).

This is the held-out validation step most novelty metrics skip. It turns
"I built a novelty scorer" into "I validated it against human judgment and it
explains X% of the variance."

---

## Install & run

```bash
pip install -r requirements.txt          # core deps only; everything runs

# End-to-end demo: score sample ideas on all 3 axes, then validate.
python scripts/demo.py                    # offline TF-IDF backend + bundled corpus
```

The demo runs with **zero network and no model downloads** using a bundled
45-paper seed corpus and a dependency-free TF-IDF embedding backend, so the whole
pipeline is reproducible anywhere (including CI).

### Scaling up on your machine

```bash
# 1) Higher-quality embeddings: SPECTER (purpose-built for scientific text).
pip install sentence-transformers torch
python scripts/demo.py --backend specter

# 2) A real, large reference corpus. arXiv is keyless and reliable (default):
python scripts/build_corpus.py --source arxiv \
    --queries "conformal prediction" "uncertainty quantification" "llm agents" \
    --per-query 300 --out data/corpus_research.json
python scripts/demo.py --backend specter --corpus data/corpus_research.json
```

`--source s2` uses Semantic Scholar instead, but its keyless endpoint is heavily
rate-limited (often returns HTTP 429 immediately); use it only with a free API key
(`--api-key` or the `S2_API_KEY` env var). arXiv needs no key and is the default.

Optional extras improve individual axes and degrade gracefully if absent:
`yake` (axis-2 keyphrases), `hdbscan` (axis-3 density clustering), `krippendorff`
(reference alpha implementation).

### On Colab

```python
!pip install -q sentence-transformers torch yake hdbscan krippendorff
# upload this folder (or git clone), then:
!python scripts/demo.py --backend specter
```

The SPECTER + Semantic Scholar path needs open network (arXiv/S2/HuggingFace),
which Colab has. GPU is optional — SPECTER runs fine on CPU for hundreds of ideas.

---

## Library use

```python
from novelty import NoveltyScorer
from novelty.corpus import Corpus

corpus  = Corpus.load_seed()                       # or Corpus.from_semantic_scholar(...)
scorer  = NoveltyScorer(corpus, backend="specter") # or "tfidf" for offline
report  = scorer.score(
    "conformal prediction for calibrating LLM agent tool-use",
    self_samples=[...],   # optional: N re-samples of the same prompt for axis 3
)
print(report.summary())
report.as_dict()          # flat dict of all axis scores
```

## Layout

```
novelty/
  embeddings.py           SPECTER + dependency-free TF-IDF backends (pluggable)
  corpus.py               load/fetch corpus, embed, nearest-neighbour search
  concepts.py             keyphrase extraction (YAKE + sklearn fallback)
  axis1_retrieval.py      retrieval novelty
  axis2_combinatorial.py  concept co-occurrence + semantic canonicalization
  axis3_self_diversity.py sample clustering (HDBSCAN + k-means fallback)
  scorer.py               orchestrator -> NoveltyReport
  validation.py           CAT: Krippendorff alpha + correlations
scripts/
  demo.py                 end-to-end demo + validation
  build_corpus.py         fetch a real Semantic Scholar corpus
data/
  seed_corpus.json        bundled 45-paper reference corpus (offline)
  sample_ideas.json       12 example ideas spanning obvious -> novel
  ratings_template.csv    CAT ratings input format (synthetic placeholder rows)
tests/
  test_smoke.py           fast end-to-end sanity checks
```

## Known limitations / next steps

- **Offline TF-IDF is a floor, not the target.** It exists so the repo runs
  anywhere. Real evaluation should use SPECTER embeddings and a corpus of
  thousands of abstracts — axis 2 in particular improves a lot with better
  embeddings and a denser co-occurrence graph.
- **Validation needs real ratings.** The shipped `ratings_template.csv` is a tiny
  synthetic placeholder (n=8); collect real multi-rater judgments (aim for
  Krippendorff α ≥ 0.667) before trusting any correlation.
- **Axis 3 needs real re-samples.** Feed N sampled generations of the *same*
  prompt (e.g. temperature 0.7–1.0), not distinct ideas. The demo's axis-3 block
  illustrates this on a controlled near-duplicate pool; wire in your own model's
  samples via `scorer.self_diversity(samples)`.
- **Balance the corpus queries.** A corpus built from a few narrow queries skews
  novelty scores — e.g. querying only "uncertainty quantification" makes almost
  every nearest neighbour a UQ paper. Use several broad, complementary queries and
  a few thousand papers so the reference set actually spans the space you score
  against.

## Embedding cache

Corpus embeddings (the slow part of a real SPECTER run) are cached to an
`.embcache.npz` file next to the corpus, keyed by a fingerprint of the backend +
corpus content. The first run embeds and saves; every later run loads in seconds.
The cache invalidates automatically if you change the corpus or switch backends.

```bash
python scripts/demo.py                 # first run: embeds + writes cache
python scripts/demo.py                 # subsequent runs: loads from cache
python scripts/demo.py --no-cache      # force recompute
```

So there is no need to "let it run overnight": the one-time embed of a
few-thousand-paper corpus is a handful of minutes on CPU, and it never repeats
unless the corpus changes.
```

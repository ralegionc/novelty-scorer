# Collecting real novelty ratings (Consensual Assessment Technique)

This turns the scorer from "behaves sensibly" into "validated against human
judgment." You collect independent human novelty ratings for a fixed set of
ideas, check that the raters agree, then correlate their consensus against the
automated axes.

Everything here is already wired to the validation harness in `novelty/`.

## What's in the packet

- `data/rating_ideas.json` — 40 ideas spanning obvious → incremental → novel,
  with stable IDs. This variety is deliberate: without a real spread of true
  novelty, no scorer can show correlation.
- `scripts/make_rating_form.gs` — a Google Apps Script that builds the rating
  form in your own Google account.
- `scripts/convert_form_responses.py` — turns the form's CSV export into the
  `rater, idea_id, rating` file the harness reads.

## Step 1 — create the form (2 minutes)

1. Open <https://script.google.com> → **New project**.
2. Delete the sample code, paste all of `scripts/make_rating_form.gs`, save.
3. Press **Run** and pick `createRatingForm`. Approve the one-time authorization
   (the script only creates a Form).
4. Open the **Execution log**. It prints two links — an EDIT link (preview) and a
   SHARE link. Send the SHARE link to your raters.

The form has a required "your name / initials" field, a required ML-familiarity
question, then all 40 ideas as 1–7 scale questions in randomized order, anchored
1 = not novel … 7 = highly novel. Idea questions are **optional**: a rater who
isn't familiar enough with an area is told to leave it blank, which the harness
treats as missing data rather than a misleading low score.

## Step 2 — recruit and run raters

Aim for **3–5 raters** who read ML papers (colleagues, grad students, ML-literate
friends). Tell them:

- Rate **novelty only** — not quality, usefulness, or feasibility.
- Work **independently**; don't discuss answers with each other.
- Rate **every** idea; go with your expert gut.

The anchored scale is in the form description, so no separate instructions sheet
is needed. Blind them to the automated scores.

## Step 3 — export the responses

In the form's **Responses** tab, click the green Sheets icon to link a
spreadsheet. In that sheet: **File → Download → Comma-separated values (.csv)**.

## Step 4 — convert and validate

```bash
python scripts/convert_form_responses.py "Form Responses 1.csv" --out data/ratings.csv
python scripts/demo.py --ratings data/ratings.csv \
    --corpus data/corpus_research.json --backend specter
```

The converter maps each response column back to its idea ID by matching the
question text, and writes `data/ratings.csv`. Blank ("can't judge") cells are
excluded automatically. To validate on only the domain-experienced subset, add
`--min-familiarity some` (or `very`) to drop less-familiar raters:

```bash
python scripts/convert_form_responses.py "Form Responses 1.csv" \
    --out data/ratings_experts.csv --min-familiarity some
```

The demo then reports:

- **Krippendorff's α** — inter-rater reliability. Read this **first**. If
  α ≥ 0.667 the raters share a novelty construct and the correlations are
  trustworthy. If α is low, the raters disagree — usually ambiguous instructions;
  tighten the anchors and re-run before interpreting anything.
- **Correlations** — each automated axis and the composite vs. the human
  consensus (Spearman, Pearson, R²), now on real data.

## Reading the result

With real ratings, the headline is: *which axis best predicts human novelty, and
how much variance does it explain.* Spearman (rank agreement) is the primary
number; R² is "fraction of variance explained." Report α alongside — a
correlation is only meaningful if the humans agreed in the first place.

Common pitfalls: too few ideas (underpowered — keep all 40), restricted range
(all ideas equally novel — the mixed set avoids this), and raters drifting into
rating *quality* instead of novelty (the anchors guard against this).

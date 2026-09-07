"""Convert a Google Forms responses export into the long-format ratings.csv the
CAT harness reads.

Google Forms exports one row per respondent, one column per question (the column
header is the idea's full text). This melts that wide sheet into the long format
`rater, idea_id, rating`, mapping each idea-text column back to its stable ID via
data/rating_ideas.json.

    python scripts/convert_form_responses.py "Form Responses.csv" --out data/ratings.csv
    python scripts/demo.py --ratings data/ratings.csv --corpus data/corpus_research.json --backend specter
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def norm(s: str) -> str:
    return " ".join((s or "").split()).strip().lower()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("responses_csv", help="the CSV exported from Google Forms/Sheets")
    ap.add_argument("--ideas", default=os.path.join(HERE, "data", "rating_ideas.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "data", "ratings.csv"))
    ap.add_argument("--rater-col", default=None,
                    help="header of the rater-ID column (default: auto-detect)")
    ap.add_argument("--min-familiarity", choices=["none", "some", "very"], default="none",
                    help="drop raters below this ML-familiarity level (default: keep all)")
    args = ap.parse_args()

    FAM_RANK = {"none": 0, "some": 1, "very": 2}

    ideas = json.load(open(args.ideas, encoding="utf-8"))
    text_to_id = {norm(d["text"]): d["id"] for d in ideas}

    with open(args.responses_csv, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        sys.exit("No rows found in the responses CSV.")
    headers = list(rows[0].keys())

    # Find the rater-ID column: explicit, else the header mentioning 'rater'/'name',
    # else the first non-timestamp column that isn't an idea.
    rater_col = args.rater_col
    if rater_col is None:
        for h in headers:
            hl = h.lower()
            if "rater" in hl or "initials" in hl or "your name" in hl:
                rater_col = h
                break
    if rater_col is None:
        for h in headers:
            if "timestamp" not in h.lower() and norm(h) not in text_to_id:
                rater_col = h
                break
    if rater_col is None:
        sys.exit("Could not find a rater-ID column; pass --rater-col 'Header text'.")

    # Optional familiarity screen column (header mentions 'familiar').
    fam_col = next((h for h in headers if "familiar" in h.lower()), None)

    def fam_level(raw: str) -> str:
        r = norm(raw)
        if r.startswith("very") or "read" in r or "publish" in r:
            return "very"
        if r.startswith("somewhat") or "some" in r:
            return "some"
        return "none"

    # Map each response column to an idea ID (by exact idea text).
    col_to_id, unmatched = {}, []
    for h in headers:
        if h in (rater_col, fam_col) or "timestamp" in h.lower():
            continue
        idea_id = text_to_id.get(norm(h))
        if idea_id:
            col_to_id[h] = idea_id
        else:
            unmatched.append(h)

    if not col_to_id:
        sys.exit("No response columns matched idea texts. Was this form built from "
                 "make_rating_form.gs / rating_ideas.json?")
    if unmatched:
        print(f"[i] {len(unmatched)} column(s) ignored (not idea questions): "
              f"{unmatched[:3]}{' ...' if len(unmatched) > 3 else ''}")

    out_rows, skipped, dropped_raters = [], 0, set()
    fam_by_rater = {}
    for r in rows:
        rater = norm(r.get(rater_col, "")) or "anonymous"
        fam = fam_level(r.get(fam_col, "")) if fam_col else "none"
        fam_by_rater[rater] = fam
        if fam_col and FAM_RANK[fam] < FAM_RANK[args.min_familiarity]:
            dropped_raters.add(rater)
            continue  # rater below the required familiarity threshold
        for col, idea_id in col_to_id.items():
            val = (r.get(col) or "").strip()
            if not val:
                skipped += 1          # blank = "not familiar enough"; correctly excluded
                continue
            try:
                rating = int(round(float(val)))
            except ValueError:
                skipped += 1
                continue
            out_rows.append((rater, idea_id, rating))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rater", "idea_id", "rating"])
        w.writerows(out_rows)

    raters = sorted({r for r, _, _ in out_rows})
    print(f"[✓] wrote {len(out_rows)} ratings from {len(raters)} raters "
          f"({', '.join(raters)}) across {len(col_to_id)} ideas -> {args.out}")
    if skipped:
        print(f"    ({skipped} blank/'can't judge' or non-numeric cells excluded)")
    if fam_col:
        counts = {}
        for lvl in fam_by_rater.values():
            counts[lvl] = counts.get(lvl, 0) + 1
        print(f"    familiarity of respondents: {counts}")
        if dropped_raters:
            print(f"    dropped {len(dropped_raters)} rater(s) below "
                  f"--min-familiarity={args.min_familiarity}: {sorted(dropped_raters)}")


if __name__ == "__main__":
    main()

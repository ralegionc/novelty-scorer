"""Build a real reference corpus from Semantic Scholar and cache it to JSON.

Run this on your own machine (the API is keyless but rate-limited). Example:

    python scripts/build_corpus.py \
        --queries "conformal prediction" "uncertainty quantification" "llm agents" \
        --per-query 200 --out data/corpus_research.json

Then point the demo/scorer at it:

    Corpus.load_seed(path="data/corpus_research.json")
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from novelty.corpus import Corpus  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--queries", nargs="+", required=True, help="search queries")
    ap.add_argument("--source", choices=["arxiv", "s2"], default="arxiv",
                    help="arxiv = keyless & reliable (default); s2 = Semantic Scholar")
    ap.add_argument("--per-query", type=int, default=200)
    ap.add_argument("--out", default="data/corpus_research.json")
    ap.add_argument("--api-key", default=os.environ.get("S2_API_KEY"))
    ap.add_argument("--pause", type=float, default=3.0,
                    help="seconds between requests (raise if you keep hitting 429)")
    args = ap.parse_args()

    if args.source == "s2" and not args.api_key:
        print("[i] No S2 API key set — the keyless endpoint is heavily rate-limited and")
        print("    often returns 429 immediately. Consider --source arxiv (keyless) or a")
        print("    free key: https://www.semanticscholar.org/product/api\n")

    def fetch(q):
        if args.source == "arxiv":
            return Corpus.from_arxiv(q, limit=args.per_query, pause=args.pause)
        return Corpus.from_semantic_scholar(
            q, limit=args.per_query, api_key=args.api_key, pause=args.pause
        )

    seen, docs = set(), []
    for q in args.queries:
        print(f"[+] fetching up to {args.per_query} from {args.source} for query: {q!r}")
        try:
            c = fetch(q)
        except Exception as e:
            print(f"    [!] skipping query {q!r}: {e}")
            continue
        for d in c.documents:
            if d.id in seen:
                continue
            seen.add(d.id)
            docs.append({"id": d.id, "title": d.title, "abstract": d.abstract, "year": d.year})
        print(f"    running total: {len(docs)} unique docs")

    if not docs:
        print("[!] No documents fetched — likely rate-limited. Wait a few minutes and "
              "retry, lower --per-query, or use an API key. Not overwriting output.")
        return

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(docs, f, ensure_ascii=False, indent=1)
    print(f"[✓] wrote {len(docs)} documents to {args.out}")


if __name__ == "__main__":
    main()

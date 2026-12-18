"""Download RepoBench-Python v1.1 from Hugging Face and save a stratified subset as JSONL.

Examples
--------
Pilot (10 tasks per split):
    python scripts/prepare_data.py --n-per-split 10 --out data/pilot

Main run (200 tasks per split, levels where a 2k budget actually binds):
    python scripts/prepare_data.py --n-per-split 200 --levels 4k 8k 12k 16k --out data/main

Every task at the chosen levels:
    python scripts/prepare_data.py --n-per-split all --out data/full
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

from rrc.data import LEVELS, SPLITS, download_subset, load_jsonl


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/pilot")
    ap.add_argument("--n-per-split", default="10", help="int or 'all'")
    ap.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    ap.add_argument("--levels", nargs="+", default=["4k", "8k", "12k", "16k"], choices=LEVELS,
                    help="RepoBench length levels to sample from. At 2k level the whole context "
                         "fits a 2k budget, so retrieval could only reorder it; default skips it.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    n = None if args.n_per_split == "all" else int(args.n_per_split)
    counts = download_subset(args.out, n, args.splits, args.levels, args.seed)
    print(json.dumps(counts, indent=2))
    for split in args.splits:
        rows = load_jsonl(f"{args.out}/{split}.jsonl")
        n_cands = [len(r["context"]) for r in rows]
        print(f"{split:18s} n={len(rows):5d}  levels={dict(Counter(r['level'] for r in rows))}  "
              f"candidates/task: median={sorted(n_cands)[len(n_cands)//2] if n_cands else 0} "
              f"max={max(n_cands, default=0)}")


if __name__ == "__main__":
    main()

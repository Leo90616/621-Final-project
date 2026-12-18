"""RepoBench-R: rank each task's candidate snippets with every retrieval method and score them.

Writes to --out:
    rankings.jsonl   full ranking per task and method (reused by run_generation.py)
    per_task.csv     Hit@1/3/5 and reciprocal rank per task and method
    summary.csv      Hit@K and MRR by split x difficulty (random = mean of 100 shuffles)
    config.json      the exact settings of the run

Example:
    python scripts/run_retrieval.py --data data/pilot --out results/pilot/retrieval
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rrc.data import candidate_texts, difficulty, gold_index, load_samples, make_query, save_jsonl
from rrc.metrics import hit_at_k, reciprocal_rank
from rrc.retrievers import HashingEncoder, RandomRetriever, build_retrievers

KS = (1, 3, 5)


def score_row(ranking, gold):
    return {**{f"hit@{k}": hit_at_k(ranking, gold, k) for k in KS}, "rr": reciprocal_rank(ranking, gold)}


def summarize(per_task: pd.DataFrame, random_rows: pd.DataFrame | None) -> pd.DataFrame:
    metric_cols = [f"hit@{k}" for k in KS] + ["rr"]
    frames = []
    for keys, label in ((["split", "difficulty"], None), (["split"], "all"), ([], "all")):
        g = per_task.groupby(["method"] + keys)[metric_cols].mean().reset_index()
        n = per_task.groupby(["method"] + keys).size().reset_index(name="n")
        g = g.merge(n, on=["method"] + keys)
        if "split" not in keys:
            g["split"] = "all"
        if "difficulty" not in keys:
            g["difficulty"] = "all"
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)

    if random_rows is not None and len(random_rows):
        rframes = []
        rep0 = random_rows[random_rows["rep"] == 0]
        for keys in (["split", "difficulty"], ["split"], []):
            # mean within each repeat, then mean and sd across repeats
            by = ["rep"] + keys
            per_rep = random_rows.groupby(by)[metric_cols].mean().reset_index()
            if keys:
                mean = per_rep.groupby(keys)[metric_cols].mean()
                sd = per_rep.groupby(keys)[metric_cols].std().add_suffix("_sd")
                n = rep0.groupby(keys).size().rename("n")
                agg = pd.concat([mean, sd, n], axis=1).reset_index()
            else:
                agg = pd.DataFrame([{**per_rep[metric_cols].mean().to_dict(),
                                     **per_rep[metric_cols].std().add_suffix("_sd").to_dict(),
                                     "n": len(rep0)}])
            agg["method"] = f"random(x{random_rows['rep'].nunique()})"
            if "split" not in keys:
                agg["split"] = "all"
            if "difficulty" not in keys:
                agg["difficulty"] = "all"
            rframes.append(agg)
        out = pd.concat([out] + rframes, ignore_index=True)

    order = {"tiny": 0, "easy": 1, "hard": 2, "all": 3}
    out["_d"] = out["difficulty"].map(order)
    out = out.sort_values(["split", "_d", "method"]).drop(columns="_d")
    for c in metric_cols:
        out[c] = (out[c] * 100).round(2)
        if f"{c}_sd" in out:
            out[f"{c}_sd"] = (out[f"{c}_sd"] * 100).round(2)
    return out.rename(columns={"rr": "mrr", "rr_sd": "mrr_sd"})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/pilot")
    ap.add_argument("--out", default="results/pilot/retrieval")
    ap.add_argument("--methods", nargs="+",
                    default=["random", "jaccard", "edit", "bm25", "dense", "hybrid"],
                    help="random jaccard edit bm25 dense hybrid dense-codebert dense-<hf id>")
    ap.add_argument("--dense-model", default="unixcoder",
                    help="encoder for 'dense' and 'hybrid': unixcoder, codebert, or a HF model id")
    ap.add_argument("--keep-lines", type=int, default=3,
                    help="query = last N lines before the target (RepoBench-R uses 3)")
    ap.add_argument("--min-candidates", type=int, default=5,
                    help="score only tasks with at least this many candidates (RepoBench-R: 5)")
    ap.add_argument("--random-repeats", type=int, default=100)
    ap.add_argument("--rrf-k", type=int, default=60)
    ap.add_argument("--lexical-tokenizer", default=None,
                    help="HF tokenizer for jaccard/edit, e.g. Salesforce/codegen-350M-multi "
                         "(default: built-in regex code tokenizer)")
    ap.add_argument("--device", default=None, help="cpu | mps | cuda (default: auto)")
    ap.add_argument("--offline-test-encoder", action="store_true",
                    help="use a hashing encoder instead of a neural model (smoke tests only)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    samples = load_samples(args.data)

    lex = None
    if args.lexical_tokenizer:
        from rrc.codetok import HFLexicalTokenizer
        lex = HFLexicalTokenizer(args.lexical_tokenizer)
    encoder = HashingEncoder() if args.offline_test_encoder else None
    retrievers = build_retrievers(args.methods, seed=args.seed, dense_model=args.dense_model,
                                  encoder=encoder, lexical_tokenizer=lex, rrf_k=args.rrf_k,
                                  device=args.device)

    rows, per_task, seconds = [], [], defaultdict(float)
    for s in tqdm(samples, desc="retrieval"):
        q = make_query(s, args.keep_lines)
        cands = candidate_texts(s)
        gold = gold_index(s)
        row = {"id": s["id"], "split": s["split"], "level": s.get("level"),
               "n_candidates": len(cands), "gold": gold, "difficulty": difficulty(len(cands)),
               "query": q, "rankings": {}}
        for name, r in retrievers.items():
            t0 = time.perf_counter()
            ranking = r.rank(q, cands, key=s["id"])
            seconds[name] += time.perf_counter() - t0
            assert sorted(ranking) == list(range(len(cands))), f"{name} returned a non-permutation"
            row["rankings"][name] = ranking
            if gold is not None and len(cands) >= args.min_candidates:
                per_task.append({"id": s["id"], "split": s["split"], "difficulty": row["difficulty"],
                                 "level": s.get("level"), "method": name, **score_row(ranking, gold)})
        rows.append(row)

    save_jsonl(rows, out / "rankings.jsonl")
    per_task_df = pd.DataFrame(per_task)
    per_task_df.to_csv(out / "per_task.csv", index=False)

    random_rows = None
    if "random" in args.methods and args.random_repeats > 1:
        rr = []
        scored = [r for r in rows if r["gold"] is not None and r["n_candidates"] >= args.min_candidates]
        for rep in range(args.random_repeats):
            rnd = RandomRetriever(seed=10_000 + rep)
            for r in scored:
                ranking = rnd.rank("", list(range(r["n_candidates"])), key=r["id"])
                rr.append({"rep": rep, "split": r["split"], "difficulty": r["difficulty"],
                           **score_row(ranking, r["gold"])})
        random_rows = pd.DataFrame(rr)

    if per_task_df.empty:
        print("No scorable tasks (need cross-file splits with >= --min-candidates candidates).")
        return
    summary = summarize(per_task_df, random_rows)
    summary.to_csv(out / "summary.csv", index=False)

    n_scored = per_task_df["id"].nunique()
    cfg = {**vars(args), "n_tasks": len(rows), "n_scored": n_scored,
           "seconds_per_method": {k: round(v, 2) for k, v in seconds.items()},
           "encoder": "hashing (offline test)" if args.offline_test_encoder else args.dense_model}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))

    view = summary[(summary["difficulty"] == "all")][
        ["split", "method", "n", "hit@1", "hit@3", "hit@5", "mrr"]]
    print(f"\nRepoBench-R on {n_scored} scored tasks (of {len(rows)}); query = last "
          f"{args.keep_lines} lines\n")
    print(view.to_string(index=False))
    print("\nseconds per method:", cfg["seconds_per_method"])
    print(f"\nwrote {out}/rankings.jsonl, per_task.csv, summary.csv")


if __name__ == "__main__":
    main()

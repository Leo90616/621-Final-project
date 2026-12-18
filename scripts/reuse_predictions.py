"""Copy finished predictions from an earlier run into a new run, so they are not generated again.

A row is copied only if the new run would build exactly the same prompt for it: same task,
condition and prompt settings, and the same retrieval ranking outcome. When the old row stores a
prompt hash it is compared directly; older rows are compared on the prompt's token counts and
on which snippets (by gold position and count) were included. Anything that does not match is
left for run_generation.py to generate.

Example (the 400 tasks from the main run are a subset of the larger sample):
    python scripts/reuse_predictions.py --src results/main/gen_2048 --data data/large \\
        --rankings results/large/retrieval/rankings.jsonl --out results/large/gen_2048 \\
        --conditions none random bm25 dense hybrid oracle --budget 2048 --infile-max 1024
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from rrc.codetok import TokenCounter
from rrc.data import gold_index, load_jsonl, load_samples
from rrc.prompts import build_prompt

# settings that change the prompt or the model output; all must match between the two runs
MUST_MATCH = ("budget", "infile_max", "top_k", "order", "num_predict")


def prompt_sha(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def oracle_ranking(base, gold):
    return base if gold is None else [gold] + [i for i in base if i != gold]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="earlier run_generation.py output folder")
    ap.add_argument("--data", required=True, help="data folder of the new run")
    ap.add_argument("--rankings", required=True, help="rankings.jsonl of the new run")
    ap.add_argument("--out", required=True, help="output folder of the new run")
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--budget", type=int, required=True, help="budget the new run will use")
    ap.add_argument("--infile-max", type=int, required=True, help="in-file cap the new run will use")
    ap.add_argument("--model", default=None,
                    help="model the new run will use (checked against the source run when given)")
    args = ap.parse_args()

    src = Path(args.src)
    cfg = json.loads((src / "config.json").read_text())
    checks = [("budget", cfg.get("budget"), args.budget), ("infile_max", cfg.get("infile_max"), args.infile_max)]
    if args.model:
        checks.append(("model", cfg.get("generator", {}).get("model"), args.model))
    mismatch = {k: (old, new) for k, old, new in checks if old != new}
    if mismatch:
        raise SystemExit(f"source run settings differ (source, new): {mismatch}; nothing copied")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"
    already = {(r["id"], r["condition"]) for r in load_jsonl(pred_path)} if pred_path.exists() else set()
    new_cfg_path = out / "config.json"
    if new_cfg_path.exists():  # the new run has started: its settings must agree with the source
        new_cfg = json.loads(new_cfg_path.read_text())
        diff = [k for k in MUST_MATCH + ("model",) if new_cfg.get(k) != cfg.get(k)]
        if diff:
            raise SystemExit(f"settings differ between {src} and {out}: {diff}; not copying")

    samples = {s["id"]: s for s in load_samples(args.data)}
    rankings = {r["id"]: r["rankings"] for r in load_jsonl(args.rankings)}
    counter = TokenCounter(cfg.get("token_counter", "tiktoken"))
    if counter.kind != cfg.get("token_counter", "tiktoken"):
        raise SystemExit("token counter differs from the source run; not copying")

    stats = Counter()
    copied = []
    for row in load_jsonl(src / "predictions.jsonl"):
        key = (row["id"], row["condition"])
        if row["condition"] not in args.conditions:
            continue
        if row["id"] not in samples:
            stats["task not in new sample"] += 1
            continue
        if key in already:
            stats["already in new run"] += 1
            continue
        s, cond = samples[row["id"]], row["condition"]
        ranks = rankings[s["id"]]
        if cond not in ("none", "oracle") and cond not in ranks:
            # e.g. the other_repo control, whose prompt depends on the whole task pool
            stats[f"condition {cond} is not copied"] += 1
            continue
        gold = gold_index(s)
        if cond == "none":
            ranking = None
        elif cond == "oracle":
            ranking = oracle_ranking(ranks["bm25"], gold)
        else:
            ranking = ranks[cond]
        p = build_prompt(s, ranking, counter, budget=cfg["budget"], infile_max=cfg["infile_max"],
                         top_k=cfg.get("top_k"), order=cfg.get("order", "most_relevant_last"))
        if "prompt_sha" in row:
            same = row["prompt_sha"] == prompt_sha(p.text)
        else:
            gold_rank = (ranking.index(gold) + 1) if (ranking and gold is not None) else None
            same = (row["prompt_tokens"] == p.n_tokens and row["crossfile_tokens"] == p.crossfile_tokens
                    and row["n_included"] == len(p.included) and row["gold_rank"] == gold_rank
                    and row["gold_in_prompt"] == bool(gold is not None and gold in p.included))
        if not same:
            stats["prompt would differ (will regenerate)"] += 1
            continue
        copied.append({**row, "prompt_sha": prompt_sha(p.text), "reused_from": str(src)})
        stats["copied"] += 1

    if copied:
        with open(pred_path, "a", encoding="utf-8") as f:
            for r in copied:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"reuse from {src} -> {out}")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()

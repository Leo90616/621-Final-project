"""RepoBench-P: next-line completion with a fixed local LLM under a fixed context budget.

For every task and every condition, builds a prompt from that condition's ranking (from
run_retrieval.py), generates with greedy decoding, keeps the first code line, and scores it
against `next_line` with exact match (EM) and edit similarity (ES).

Conditions
    none        no cross-file context (in-file code only)
    <method>    any method in rankings.jsonl: random, jaccard, edit, bm25, dense, hybrid, ...
    oracle      gold snippet first, then BM25 order (upper bound for perfect top-1 retrieval)
    other_repo  control: snippets from tasks in *other* repositories, with as many cross-file
                tokens as the random condition has for the same task (needs random rankings)

Writes to --out: predictions.jsonl (one row per task x condition; resumable),
summary.csv, config.json. The response cache in --cache makes reruns free.

Examples
    # check prompt sizes and gold coverage without running a model
    python scripts/run_generation.py --data data/pilot \
        --rankings results/pilot/retrieval/rankings.jsonl --out results/pilot/gen_2048 --dry-run

    # run with Ollama (start the app first and `ollama pull deepseek-coder:1.3b-base`)
    python scripts/run_generation.py --data data/pilot \
        --rankings results/pilot/retrieval/rankings.jsonl --out results/pilot/gen_2048
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
from tqdm import tqdm

from rrc.codetok import TokenCounter
from rrc.controls import donor_context
from rrc.data import append_jsonl, difficulty, gold_index, load_jsonl, load_samples
from rrc.llm import CachedGenerator, build_generator
from rrc.metrics import edit_similarity, exact_match, first_code_line
from rrc.prompts import build_prompt

DEFAULT_CONDITIONS = ["none", "random", "jaccard", "bm25", "dense", "hybrid", "oracle"]
BUILT_IN = ("none", "oracle", "other_repo")  # conditions that are not a rankings.jsonl method


def auto_batch_size(generator, budget: int) -> int:
    """Batch only where it pays off: a CUDA GPU (e.g. Colab's T4) with the HF backend."""
    if getattr(generator, "device", None) == "cuda":
        return 8 if budget <= 2048 else 4
    return 1


def oracle_ranking(base: list[int], gold: int | None) -> list[int]:
    if gold is None:
        return base
    return [gold] + [i for i in base if i != gold]


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for keys in (["split"], []):
        g = df.groupby(["condition"] + keys).agg(
            n=("em", "size"), em=("em", "mean"), es=("es", "mean"),
            gold_in_prompt=("gold_in_prompt", "mean"), snippets=("n_included", "mean"),
            prompt_tokens=("prompt_tokens", "mean"), latency_s=("latency_s", "mean"),
        ).reset_index()
        if not keys:
            g["split"] = "all"
        frames.append(g)
    out = pd.concat(frames, ignore_index=True)
    out["em"] = (out["em"] * 100).round(2)
    out["es"] = out["es"].round(2)
    out["gold_in_prompt"] = (out["gold_in_prompt"] * 100).round(1)
    out["snippets"] = out["snippets"].round(2)
    out["prompt_tokens"] = out["prompt_tokens"].round(0)
    out["latency_s"] = out["latency_s"].round(3)
    return out[["split", "condition", "n", "em", "es", "gold_in_prompt", "snippets",
                "prompt_tokens", "latency_s"]].sort_values(["split", "em"], ascending=[True, False])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data/pilot")
    ap.add_argument("--rankings", default="results/pilot/retrieval/rankings.jsonl")
    ap.add_argument("--out", default="results/pilot/gen_2048")
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--splits", nargs="+", default=None, help="restrict to these splits")
    ap.add_argument("--limit", type=int, default=None, help="max tasks per split (for quick runs)")
    ap.add_argument("--budget", type=int, default=2048, help="total prompt budget (cl100k tokens)")
    ap.add_argument("--infile-max", type=int, default=1024, help="cap on the in-file part")
    ap.add_argument("--top-k", type=int, default=None, help="max snippets (default: fill budget)")
    ap.add_argument("--order", default="most_relevant_last",
                    choices=["most_relevant_last", "most_relevant_first"])
    ap.add_argument("--backend", default="ollama", choices=["ollama", "hf", "mock"])
    ap.add_argument("--model", default=None,
                    help="ollama tag (default deepseek-coder:1.3b-base) or HF id for --backend hf")
    ap.add_argument("--host", default="http://localhost:11434")
    ap.add_argument("--num-predict", type=int, default=64)
    ap.add_argument("--cache", default="results/llm_cache.sqlite")
    ap.add_argument("--token-counter", default="tiktoken", choices=["tiktoken", "approx"])
    ap.add_argument("--dry-run", action="store_true", help="build prompts only, no model calls")
    ap.add_argument("--show-prompt", type=int, default=0, help="print the first N prompts")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="prompts per model call (default: 8 on a CUDA GPU, 4 for budgets > 2048, "
                         "else 1)")
    ap.add_argument("--no-early-stop", action="store_true",
                    help="hf backend: always generate --num-predict tokens (same predictions, slower)")
    ap.add_argument("--control-seed", type=int, default=0,
                    help="seed for choosing the other repositories in the other_repo control")
    args = ap.parse_args()
    if args.infile_max >= args.budget:
        ap.error("--infile-max must be smaller than --budget")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pred_path = out / "predictions.jsonl"

    samples = load_samples(args.data)
    pool = samples  # donors for the other_repo control: every task in --data, before filtering
    if args.splits:
        samples = [s for s in samples if s["split"] in args.splits]
    if args.limit:
        per = {}
        kept = []
        for s in samples:
            per[s["split"]] = per.get(s["split"], 0) + 1
            if per[s["split"]] <= args.limit:
                kept.append(s)
        samples = kept
    rankings = {r["id"]: r["rankings"] for r in load_jsonl(args.rankings)}
    missing = [c for c in args.conditions if c not in BUILT_IN
               and c not in next(iter(rankings.values()))]
    if missing:
        ap.error(f"conditions {missing} are not in {args.rankings}; run run_retrieval.py with them")
    if "oracle" in args.conditions and "bm25" not in next(iter(rankings.values())):
        ap.error("the oracle condition needs bm25 rankings")
    if "other_repo" in args.conditions:
        if "random" not in next(iter(rankings.values())):
            ap.error("the other_repo control needs random rankings (it matches their context size)")
        if len({s["repo_name"] for s in pool}) < 2:
            ap.error("the other_repo control needs tasks from at least two repositories in --data")

    counter = TokenCounter(args.token_counter)
    gen = None
    if not args.dry_run:
        gen = CachedGenerator(build_generator(args.backend, args.model, budget=args.budget,
                                              num_predict=args.num_predict, host=args.host,
                                              early_stop=not args.no_early_stop),
                              args.cache)

    done = set()
    if pred_path.exists() and not args.dry_run:
        done = {(r["id"], r["condition"]) for r in load_jsonl(pred_path)}

    # Build every prompt first (cheap), then run the model in batches.
    jobs = []  # (sample, built prompt, output row)
    shown = 0
    for s in samples:
        gold = gold_index(s)
        ranks = rankings[s["id"]]
        for cond in args.conditions:
            if (s["id"], cond) in done:
                continue
            extra = {}
            if cond == "other_repo":
                # Same amount of cross-file text as the random condition, but from other repositories.
                # The task's own gold snippet cannot be in this prompt, so gold fields are empty.
                rnd = build_prompt(s, ranks["random"], counter, budget=args.budget,
                                   infile_max=args.infile_max, top_k=args.top_k, order=args.order)
                donors, donor_ids = donor_context(s, pool, counter, rnd.crossfile_tokens,
                                                  seed=args.control_seed)
                p = build_prompt({**s, "context": donors}, list(range(len(donors))), counter,
                                 budget=args.budget, infile_max=args.infile_max, top_k=args.top_k,
                                 order=args.order, max_crossfile_tokens=rnd.crossfile_tokens)
                row_gold, ranking, gold_in, binds = None, None, False, rnd.budget_binds
                extra = {"donor_ids": donor_ids, "matched_crossfile_tokens": rnd.crossfile_tokens}
            else:
                if cond == "none":
                    ranking = None
                elif cond == "oracle":
                    ranking = oracle_ranking(ranks["bm25"], gold)
                else:
                    ranking = ranks[cond]
                p = build_prompt(s, ranking, counter, budget=args.budget, infile_max=args.infile_max,
                                 top_k=args.top_k, order=args.order)
                row_gold, gold_in, binds = gold, bool(gold is not None and gold in p.included), p.budget_binds
            if shown < args.show_prompt:
                print(f"\n{'=' * 30} {s['id']} [{cond}] {p.n_tokens} tokens {'=' * 30}\n"
                      f"{p.text}<<< target: {s['next_line']!r}")
                shown += 1
            jobs.append((s, p, {
                "id": s["id"], "split": s["split"], "level": s.get("level"),
                "difficulty": difficulty(len(s["context"])), "condition": cond,
                "budget": args.budget, "n_candidates": len(s["context"]), "gold": row_gold,
                "gold_rank": (ranking.index(row_gold) + 1) if (ranking and row_gold is not None) else None,
                "gold_in_prompt": gold_in,
                "n_included": len(p.included), "last_truncated": p.last_truncated,
                "budget_binds": binds, "prompt_tokens": p.n_tokens,
                "infile_tokens": p.infile_tokens, "crossfile_tokens": p.crossfile_tokens,
                "prompt_sha": hashlib.sha1(p.text.encode()).hexdigest()[:16],
                **extra,
            }))
    dry_rows = [row for _, _, row in jobs] if args.dry_run else []

    overflow = 0
    t_start = time.time()
    if not args.dry_run:
        bs = args.batch_size or auto_batch_size(gen.inner, args.budget)
        if done:
            print(f"resuming: {len(done)} rows already in {pred_path}, {len(jobs)} to go")
        print(f"generating {len(jobs)} completions with {gen.name}, batch size {bs}")
        bar = tqdm(total=len(jobs), desc="generation")
        # Jobs stay in task order (so a partial run covers every condition for the first
        # tasks); within a window of a few batches, similar lengths are batched together.
        window = bs * 8
        for w in range(0, len(jobs), window):
            chunk = sorted(jobs[w: w + window], key=lambda j: j[1].n_tokens)
            for b in range(0, len(chunk), bs):
                batch = chunk[b: b + bs]
                results = gen.generate_batch([p.text for _, p, _ in batch])
                for (s, p, row), res in zip(batch, results):
                    pred = first_code_line(res.text)
                    gt = s["next_line"]
                    num_ctx = getattr(gen.inner, "num_ctx", None)
                    if num_ctx and res.prompt_tokens and res.prompt_tokens >= num_ctx - args.num_predict:
                        overflow += 1
                    row.update({
                        "model_prompt_tokens": res.prompt_tokens,
                        "completion_tokens": res.completion_tokens, "latency_s": res.latency_s,
                        "batch_size": len(batch), "cached": res.cached, "raw": res.text,
                        "pred": pred, "gt": gt, "em": exact_match(pred, gt),
                        "es": edit_similarity(pred, gt),
                    })
                    append_jsonl(row, pred_path)
                bar.update(len(batch))
        bar.close()

    if args.dry_run:
        df = pd.DataFrame(dry_rows)
        view = df.groupby("condition").agg(
            n=("id", "size"), prompt_tokens=("prompt_tokens", "mean"),
            crossfile_tokens=("crossfile_tokens", "mean"),
            snippets=("n_included", "mean"), gold_in_prompt=("gold_in_prompt", "mean"),
            budget_binds=("budget_binds", "mean")).round(3)
        print(f"\nDry run, budget={args.budget} ({counter.kind} tokens)\n")
        print(view.to_string())
        df.to_csv(out / "dry_run.csv", index=False)
        return

    df = pd.DataFrame(load_jsonl(pred_path))
    df = df[df["condition"].isin(args.conditions)]
    summary = summarize(df)
    summary.to_csv(out / "summary.csv", index=False)
    cfg = {**vars(args), "generator": gen.config(), "token_counter": counter.kind,
           "n_rows": len(df), "wall_seconds": round(time.time() - t_start, 1),
           "context_overflow_warnings": overflow}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"\nRepoBench-P, budget={args.budget} {counter.kind} tokens, model={gen.name}\n")
    print(summary.to_string(index=False))
    if overflow:
        print(f"\nWARNING: {overflow} prompts reached the model's num_ctx and may have been "
              "truncated by Ollama; raise num_ctx in rrc/llm.py:build_generator.")
    print(f"\nwrote {pred_path} and {out}/summary.csv")


if __name__ == "__main__":
    main()

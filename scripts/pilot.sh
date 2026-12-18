#!/usr/bin/env bash
# Pilot (proposal "Next steps" 1-3): 10 tasks per split, all retrievers, one local model,
# two budgets. Takes roughly 10-30 minutes on an Apple-silicon Mac; most of it is the LLM.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=data/pilot
OUT=results/pilot
MODEL=${MODEL:-deepseek-coder:1.3b-base}

python scripts/check_env.py

# 1. data: 10 tasks per split from levels where a 2k budget binds
python scripts/prepare_data.py --n-per-split 10 --levels 4k 8k 12k 16k --out "$DATA"

# 2. RepoBench-R: rank candidates with every method, score Hit@K / MRR
python scripts/run_retrieval.py --data "$DATA" --out "$OUT/retrieval" \
    --methods random jaccard edit bm25 dense dense-codebert hybrid

# 3. look at prompt sizes and gold coverage before spending model time
python scripts/run_generation.py --data "$DATA" --rankings "$OUT/retrieval/rankings.jsonl" \
    --out "$OUT/gen_2048" --budget 2048 --infile-max 1024 --dry-run

# 4. RepoBench-P at two budgets (cached, resumable: rerun after an interruption)
for B in 1024 2048; do
  python scripts/run_generation.py --data "$DATA" --rankings "$OUT/retrieval/rankings.jsonl" \
      --out "$OUT/gen_$B" --budget "$B" --infile-max $((B / 2)) --model "$MODEL" \
      --conditions none random jaccard bm25 dense hybrid oracle
done

# 5. tables + figures
python scripts/analyze.py --retrieval "$OUT/retrieval" \
    --generation "$OUT/gen_1024" "$OUT/gen_2048" --out "$OUT/report"
echo "Report: $OUT/report/report.md"

#!/usr/bin/env bash
# Main run. Size it from the pilot: results/pilot/gen_2048/config.json records wall time,
# and each predictions row has latency_s. Defaults: 200 tasks per cross-file split + 100
# in-file control tasks, all conditions at 2048, a budget sweep for the key conditions.
# Every step is resumable; rerun the script after an interruption.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=data/main
OUT=results/main
MODEL=${MODEL:-deepseek-coder:1.3b-base}
N=${N:-200}

python scripts/prepare_data.py --n-per-split "$N" --levels 4k 8k 12k 16k --out "$DATA" \
    --splits cross_file_first cross_file_random
python scripts/prepare_data.py --n-per-split 100 --levels 4k 8k 12k 16k --out "$DATA" \
    --splits in_file

python scripts/run_retrieval.py --data "$DATA" --out "$OUT/retrieval" \
    --methods random jaccard edit bm25 dense dense-codebert hybrid

# Primary comparison (RQ): all conditions at the 2k budget from the proposal
python scripts/run_generation.py --data "$DATA" --rankings "$OUT/retrieval/rankings.jsonl" \
    --out "$OUT/gen_2048" --budget 2048 --infile-max 1024 --model "$MODEL" \
    --conditions none random jaccard bm25 dense hybrid oracle

# Budget sweep (analysis Q3): fewer conditions to keep the run time reasonable
for B in 1024 4096; do
  python scripts/run_generation.py --data "$DATA" --rankings "$OUT/retrieval/rankings.jsonl" \
      --out "$OUT/gen_$B" --budget "$B" --infile-max $((B / 2)) --model "$MODEL" \
      --conditions none bm25 dense hybrid oracle --splits cross_file_first cross_file_random
done

python scripts/analyze.py --retrieval "$OUT/retrieval" \
    --generation "$OUT/gen_1024" "$OUT/gen_2048" "$OUT/gen_4096" --main-budget 2048 \
    --out "$OUT/report"
echo "Report: $OUT/report/report.md"

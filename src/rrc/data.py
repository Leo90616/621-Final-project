"""Loading, sampling and query construction for RepoBench-Python v1.1.

Each RepoBench v1.1 sample is one next-line completion task:

    repo_name, file_path      where the line lives
    context                   list of cross-file candidate snippets {identifier, path, snippet}
    gold_snippet_index        index into `context` of the snippet the next line uses
                              (only meaningful for the two cross_file_* splits)
    import_statement          imports of the current file
    cropped_code              current file up to (not including) the target line
    next_line                 the target line (ground truth)
    level                     prompt-length bucket (2k ... 128k GPT-4 tokens)

RepoBench-R (retrieval) is derived from the same samples: the candidates are `context`
and the label is `gold_snippet_index`, exactly as in the original RepoBench-R task.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Iterable

HF_DATASET = "tianyang/repobench_python_v1.1"
SPLITS = ("cross_file_first", "cross_file_random", "in_file")
CROSS_FILE_SPLITS = ("cross_file_first", "cross_file_random")
LEVELS = ("2k", "4k", "8k", "12k", "16k", "24k", "32k", "64k", "128k")

# Fields kept when we save a subset (all_code is dropped: it can be ~750 KB per row and is
# never used for prediction).
KEEP_FIELDS = (
    "repo_name", "file_path", "context", "import_statement", "token_num",
    "cropped_code", "next_line", "gold_snippet_index", "created_at", "level",
)


# --------------------------------------------------------------------------- I/O

def load_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: Iterable[dict], path: str | Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            n += 1
    return n


def append_jsonl(row: dict, path: str | Path) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_samples(data_dir: str | Path, splits: Iterable[str] = SPLITS) -> list[dict]:
    """Load every `<split>.jsonl` found in `data_dir` (written by scripts/prepare_data.py)."""
    data_dir = Path(data_dir)
    out: list[dict] = []
    for split in splits:
        p = data_dir / f"{split}.jsonl"
        if p.exists():
            out.extend(load_jsonl(p))
    if not out:
        raise FileNotFoundError(f"No <split>.jsonl files found in {data_dir}")
    return out


# ----------------------------------------------------------------------- sampling

def stratified_sample(levels_of_rows: list[str], n: int | None, levels: Iterable[str],
                      seed: int) -> list[int]:
    """Pick row indices, spreading `n` as evenly as possible over `levels`.

    If a level has fewer rows than its quota, the shortfall is filled at random from the
    remaining eligible rows. `n=None` returns every eligible row. Output is sorted.
    """
    levels = list(levels)
    by_level: dict[str, list[int]] = defaultdict(list)
    for i, lv in enumerate(levels_of_rows):
        if lv in levels:
            by_level[lv].append(i)
    eligible = [i for lv in levels for i in by_level[lv]]
    if n is None or n >= len(eligible):
        return sorted(eligible)

    rng = random.Random(seed)
    quota = {lv: n // len(levels) for lv in levels}
    for lv in levels[: n % len(levels)]:
        quota[lv] += 1
    chosen: list[int] = []
    for lv in levels:
        pool = by_level[lv][:]
        rng.shuffle(pool)
        chosen.extend(pool[: quota[lv]])
    if len(chosen) < n:
        taken = set(chosen)
        rest = [i for i in eligible if i not in taken]
        rng.shuffle(rest)
        chosen.extend(rest[: n - len(chosen)])
    return sorted(chosen)


def download_subset(out_dir: str | Path, n_per_split: int | None, splits: Iterable[str],
                    levels: Iterable[str], seed: int = 42) -> dict[str, int]:
    """Download RepoBench-Python v1.1 from Hugging Face and save a stratified subset."""
    from datasets import load_dataset  # optional dependency

    out_dir = Path(out_dir)
    counts = {}
    for split in splits:
        ds = load_dataset(HF_DATASET, split=split)
        idx = stratified_sample(ds["level"], n_per_split, levels, seed)
        sub = ds.select(idx)
        rows = []
        for orig_i, row in zip(idx, sub):
            r = {k: row[k] for k in KEEP_FIELDS if k in row}
            r["id"] = f"{split}/{orig_i}"
            r["split"] = split
            rows.append(r)
        counts[split] = save_jsonl(rows, out_dir / f"{split}.jsonl")
    # one entry per split, so several calls into the same folder (e.g. a smaller in_file
    # control set) keep a complete record
    meta_path = out_dir / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"dataset": HF_DATASET}
    for split, n in counts.items():
        meta.setdefault("splits", {})[split] = {"n": n, "n_requested": n_per_split,
                                                "levels": list(levels), "seed": seed}
    meta_path.write_text(json.dumps(meta, indent=2))
    return counts


# -------------------------------------------------------------------- task helpers

def candidate_texts(sample: dict) -> list[str]:
    """The text each retriever scores: the candidate snippet body."""
    return [c.get("snippet") or "" for c in sample["context"]]


def gold_index(sample: dict) -> int | None:
    """Gold candidate index, or None when the sample has no valid cross-file gold."""
    g = sample.get("gold_snippet_index")
    if g is None or sample.get("split") == "in_file":
        return None
    if 0 <= int(g) < len(sample["context"]):
        return int(g)
    return None


def difficulty(n_candidates: int) -> str:
    """RepoBench-R buckets: easy = 5-9 candidates, hard = 10+; fewer than 5 is 'tiny'."""
    if n_candidates < 5:
        return "tiny"
    return "easy" if n_candidates < 10 else "hard"


def make_query(sample: dict, keep_lines: int = 3) -> str:
    """Retrieval query = the last `keep_lines` lines of the in-file code before the target.

    RepoBench-R uses keep_lines=3. Trailing newlines are stripped first so the query
    always holds `keep_lines` real lines when the file has that many.
    """
    code = sample["cropped_code"].rstrip("\n")
    lines = code.split("\n")
    return "\n".join(lines[-keep_lines:]) if keep_lines > 0 else code

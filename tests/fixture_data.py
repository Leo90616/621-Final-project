"""Synthetic tasks in RepoBench v1.1 format, for offline tests of the pipeline.

The numbers these produce are meaningless; they only exercise the code paths.
"""

from __future__ import annotations

import random
from pathlib import Path

from rrc.data import save_jsonl

VERBS = ["load", "save", "parse", "build", "compute", "render", "fetch", "update", "validate", "merge"]
NOUNS = ["config", "user", "image", "token", "graph", "matrix", "record", "session", "cache", "report"]


def _snippet(verb, noun, rng):
    arg = rng.choice(["path", "data", "items", "value", "ctx"])
    body = rng.choice([f"return {noun}_{arg}", f"{noun} = {arg}.copy()\n    return {noun}",
                       f"for x in {arg}:\n        yield x"])
    return f"def {verb}_{noun}({arg}, **kwargs):\n    \"\"\"{verb.title()} the {noun}.\"\"\"\n    {body}"


def make_task(split, i, rng, n_cands):
    pairs = rng.sample([(v, n) for v in VERBS for n in NOUNS], n_cands)
    context = [{"identifier": f"{v}_{n}", "path": f"pkg/{n}s.py", "snippet": _snippet(v, n, rng)}
               for v, n in pairs]
    gold = rng.randrange(n_cands)
    gv, gn = pairs[gold]
    filler = "\n".join(f"x{j} = {j}" for j in range(rng.randint(5, 40)))
    cropped = (f"import os\n\n{filler}\n\ndef main({gn}_path):\n"
               f"    # {gv} the {gn} before use\n    {gn}_path = os.path.abspath({gn}_path)\n")
    next_line = f"    {gn} = {gv}_{gn}({gn}_path)"
    if split == "in_file":
        next_line = "    print(x0)"
    return {
        "id": f"{split}/{i}", "split": split, "repo_name": f"demo/repo{i % 3}",
        "file_path": "pkg/main.py", "context": context,
        "import_statement": "\n".join(f"from pkg.{n}s import {v}_{n}" for v, n in pairs[:3]),
        "token_num": 0, "cropped_code": cropped, "next_line": next_line,
        "gold_snippet_index": gold if split != "in_file" else -1,
        "created_at": "2023-12-01 00:00:00+00:00", "level": rng.choice(["4k", "8k"]),
    }


def make_samples(n_per_split=12, seed=0):
    rng = random.Random(seed)
    out = {}
    for split in ("cross_file_first", "cross_file_random", "in_file"):
        out[split] = [make_task(split, i, rng, rng.choice([3, 6, 8, 12, 20]))
                      for i in range(n_per_split)]
    return out


def write_fixture(data_dir: str | Path, n_per_split=12, seed=0) -> Path:
    data_dir = Path(data_dir)
    for split, rows in make_samples(n_per_split, seed).items():
        save_jsonl(rows, data_dir / f"{split}.jsonl")
    return data_dir


if __name__ == "__main__":
    import sys
    out = sys.argv[1] if len(sys.argv) > 1 else "data/fixture"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    print(write_fixture(out, n_per_split=n))

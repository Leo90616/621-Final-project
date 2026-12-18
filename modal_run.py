"""Run the CS621 final experiment on Modal (one H100) instead of Colab.

Same steps and arguments as colab/CS621_Final_Run.ipynb, with two differences:
  * every completion is generated fresh (no answers are copied from the main run), so the
    final run comes from one GPU type and one code version;
  * a larger batch (32, or 16 at 4,096 tokens) to keep the H100 busy.
The experiment code in scripts/ and src/rrc/ is run unchanged.

Storage (Modal Volumes)
  cs621-runs       /main   the midterm (500-task) run, uploaded once from data/main and results/main
                   /final  data/ and results/ of the final run
                   /test   the same layout, for the small test run
  cs621-hf-cache   models and the RepoBench download, kept between jobs

Usage (from the repository root, with `pip install modal` and `modal setup` done)
  modal run modal_run.py::upload                              # once: send the midterm-run results
  modal run modal_run.py::start --tag test --n-per-split 5 --sweep   # small end-to-end test
  modal run --detach modal_run.py::start                      # the final run (1,400 tasks)
  modal run --detach modal_run.py::start --sweep              # ... plus the optional O1 sweep
  modal run modal_run.py::start --stage report                # run a single stage
  mkdir -p modal_out && modal volume get cs621-runs /final modal_out/
      # download data/ and results/ of the final run into modal_out/final/ (the local folder
      # must exist first, or every file is written to the same path and only the last survives)
"""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
MAIN_DATA_LOCAL, MAIN_RESULTS_LOCAL = HERE / "data/main", HERE / "results/main"   # the midterm run

# ------------------------------------------------------------------------- settings
# The same settings as the Colab notebook's settings cell.
MODEL = "deepseek-ai/deepseek-coder-1.3b-base"
LEVELS = ["4k", "8k", "12k", "16k"]
FINAL_CONDITIONS = ["none", "random", "bm25", "dense", "hybrid", "oracle", "other_repo"]
RETRIEVERS = ["random", "jaccard", "edit", "bm25", "dense", "dense-codebert", "hybrid"]
FIXED_INFILE, FIXED_BUDGETS = 512, [1024, 2048, 4096]
FIXED_CONDITIONS = ["none", "random", "bm25", "oracle"]
CROSS_SPLITS = ["cross_file_first", "cross_file_random"]

# "H100!" never runs on an H200 instead (Modal may upgrade a plain "H100"), so every answer
# comes from the same GPU type, even after a preemption restart.
GPU = "H100!"

def batch_size(budget: int) -> int:
    return 32 if budget <= 2048 else 16

# ----------------------------------------------------------------------- Modal setup
VOL, HF, PROJECT = "/vol", "/hf", "/root/project"
MAIN_DATA, MAIN_RESULTS = f"{VOL}/main/data/main", f"{VOL}/main/results/main"

app = modal.App("cs621-final")
runs = modal.Volume.from_name("cs621-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("cs621-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    # the dependencies of pyproject.toml with the [data] and [dense] extras
    .uv_pip_install(
        "numpy>=1.24", "pandas>=2.0", "scipy>=1.10", "matplotlib>=3.7", "rapidfuzz>=3.0",
        "tiktoken>=0.5", "requests>=2.31", "tqdm>=4.66", "tabulate>=0.9",
        "datasets>=2.18", "torch>=2.4", "transformers>=4.45,<5",
    )
    .env({"HF_HOME": HF, "TIKTOKEN_CACHE_DIR": f"{HF}/tiktoken", "PYTHONPATH": f"{PROJECT}/src",
          "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(HERE / "scripts", f"{PROJECT}/scripts", ignore=["**/__pycache__"])
    .add_local_dir(HERE / "src", f"{PROJECT}/src", ignore=["**/__pycache__", "**/*.egg-info"])
)
volumes = {VOL: runs, HF: hf_cache}
cpu_job = dict(image=image, volumes=volumes, memory=16384, timeout=2 * 3600)
gpu_job = dict(image=image, volumes=volumes, gpu=GPU, memory=32768, timeout=8 * 3600)


# -------------------------------------------------------------------------- helpers

def folders(tag: str) -> tuple[str, str]:
    return f"{VOL}/{tag}/data", f"{VOL}/{tag}/results"


def sh(*args) -> None:
    cmd = ["python", *map(str, args)]
    print("\n$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT, check=True)


def repair_predictions(root: str) -> None:
    """Drop a half-written last line from every predictions.jsonl under `root`.

    Modal saves Volumes every few seconds while a job runs; if a job is preempted right after a
    save that caught a line mid-write, the file ends without a newline and the scripts would
    fail to read it on resume. The dropped answer is simply generated again.
    """
    for p in Path(root).rglob("predictions.jsonl"):
        raw = p.read_bytes()
        if raw and not raw.endswith(b"\n"):
            p.write_bytes(raw[: raw.rfind(b"\n") + 1])
            print(f"repaired {p}: removed an incomplete last line")


def count_rows(path: Path) -> int:
    return sum(1 for _ in open(path)) if path.exists() else 0


def done(*vols) -> None:
    for v in vols:
        v.commit()


# --------------------------------------------------------------------------- stages

@app.function(**cpu_job)
def data(tag: str = "final", n_per_split: int = 700):
    """F1: sample the cross-file tasks from RepoBench-Python v1.1."""
    runs.reload()
    D, _ = folders(tag)
    if Path(f"{D}/large/cross_file_random.jsonl").exists():
        print(f"{D}/large already exists")
    else:
        sh("scripts/prepare_data.py", "--n-per-split", n_per_split, "--levels", *LEVELS,
           "--out", f"{D}/large", "--splits", *CROSS_SPLITS)
    done(runs, hf_cache)


@app.function(**gpu_job)
def retrieval(tag: str = "final"):
    """F2: rank every task's candidates with every method (Hit@k, MRR)."""
    runs.reload()
    D, R = folders(tag)
    if Path(f"{R}/large/retrieval/rankings.jsonl").exists():
        print("retrieval already done")
    else:
        sh("scripts/run_retrieval.py", "--data", f"{D}/large", "--out", f"{R}/large/retrieval",
           "--methods", *RETRIEVERS)
    done(runs, hf_cache)


@app.function(**cpu_job)
def dryrun(tag: str = "final"):
    """F4: build the prompts without the model; check that other_repo matches random's size."""
    import pandas as pd

    runs.reload()
    D, R = folders(tag)
    out = f"{R}/large/dry_run"
    sh("scripts/run_generation.py", "--data", f"{D}/large",
       "--rankings", f"{R}/large/retrieval/rankings.jsonl", "--out", out,
       "--budget", 2048, "--infile-max", 1024, "--conditions", "none", "random", "other_repo",
       "--dry-run")
    df = pd.read_csv(f"{out}/dry_run.csv")
    tok = df.pivot(index="id", columns="condition", values="crossfile_tokens")
    ratio = (tok["other_repo"] / tok["random"]).dropna()
    print(f"\nother_repo / random cross-file tokens per task: median {ratio.median():.3f}, "
          f"min {ratio.min():.3f}, max {ratio.max():.3f}; "
          f"{(ratio >= 0.95).mean():.1%} of tasks within 5%")
    done(runs)


@app.function(**gpu_job)
def generate(tag: str = "final"):
    """F5: every condition on every task, generated fresh (resumable)."""
    runs.reload()
    D, R = folders(tag)
    out = Path(f"{R}/large/gen_2048")
    repair_predictions(str(out.parent))
    before, t0 = count_rows(out / "predictions.jsonl"), time.time()
    sh("scripts/run_generation.py", "--data", f"{D}/large",
       "--rankings", f"{R}/large/retrieval/rankings.jsonl", "--out", out,
       "--budget", 2048, "--infile-max", 1024, "--backend", "hf", "--model", MODEL,
       "--cache", "/tmp/llm_cache.sqlite", "--batch-size", batch_size(2048),
       "--conditions", *FINAL_CONDITIONS)
    n, secs = count_rows(out / "predictions.jsonl") - before, time.time() - t0
    if n:
        print(f"\nSPEED: {n} completions in {secs:.0f} s = {secs / n:.3f} s each "
              f"(includes loading the model)")
    done(runs, hf_cache)


@app.function(**gpu_job)
def sweep(tag: str = "final", limit: int = 0):
    """O1 (optional): budgets 1,024 / 2,048 / 4,096 with the in-file code fixed at 512 tokens,
    on the main run's 400 cross-file tasks, generated fresh."""
    runs.reload()
    _, R = folders(tag)
    repair_predictions(f"{R}/budget_fixed")
    for B in FIXED_BUDGETS:
        sh("scripts/run_generation.py", "--data", MAIN_DATA,
           "--rankings", f"{MAIN_RESULTS}/retrieval/rankings.jsonl",
           "--out", f"{R}/budget_fixed/gen_{B}", "--budget", B, "--infile-max", FIXED_INFILE,
           "--backend", "hf", "--model", MODEL, "--cache", "/tmp/llm_cache.sqlite",
           "--batch-size", batch_size(B), "--conditions", *FIXED_CONDITIONS,
           "--splits", *CROSS_SPLITS, *(["--limit", limit] if limit else []))
        runs.commit()
    done(runs, hf_cache)


def sweep_complete(R: str) -> bool:
    """True when every budget of the O1 sweep covers the same (task, condition) pairs."""
    keys = []
    for B in FIXED_BUDGETS:
        p = Path(f"{R}/budget_fixed/gen_{B}/predictions.jsonl")
        if not p.exists():
            return False
        keys.append({(r["id"], r["condition"]) for r in map(json.loads, open(p))})
    return bool(keys[0]) and all(k == keys[0] for k in keys)


@app.function(**cpu_job)
def report(tag: str = "final"):
    """R1: the final report (report.md, CSV tables, figures)."""
    runs.reload()
    D, R = folders(tag)
    fixed = []
    if sweep_complete(R):
        fixed = ["--fixed-sweep", f"{R}/budget_fixed"]
    elif Path(f"{R}/budget_fixed").exists():
        print("NOTE: the O1 sweep is incomplete, so the report leaves it out")
    out = f"{R}/final/report"
    sh("scripts/final_report.py", "--retrieval", f"{R}/large/retrieval",
       "--generation", f"{R}/large/gen_2048", "--data", f"{D}/large", "--main", MAIN_RESULTS,
       *fixed, "--out", out)
    done(runs)
    print(f"\nreport written to cs621-runs:{out.removeprefix(VOL)}")


STAGES = {"data": data, "retrieval": retrieval, "dryrun": dryrun, "generate": generate,
          "sweep": sweep, "report": report}


@app.function(image=image, volumes=volumes, timeout=24 * 3600)
def pipeline(tag: str = "final", n_per_split: int = 700, with_sweep: bool = False,
             sweep_limit: int = 0):
    """Every stage in order on Modal; stops at the first failure."""
    if not Path(f"{MAIN_RESULTS}/gen_2048/predictions.jsonl").exists():
        raise SystemExit("the main-run results are missing: run `modal run modal_run.py::upload` first")
    data.remote(tag, n_per_split)
    retrieval.remote(tag)
    dryrun.remote(tag)
    generate.remote(tag)
    if with_sweep:
        sweep.remote(tag, sweep_limit)
    report.remote(tag)


# ---------------------------------------------------------------------- entrypoints

@app.local_entrypoint()
def upload():
    """Send data/main and results/main (the midterm run, 19 MB) to cs621-runs:/main."""
    if not (MAIN_RESULTS_LOCAL / "gen_2048/predictions.jsonl").exists():
        raise SystemExit(f"midterm-run results not found in {MAIN_RESULTS_LOCAL}")
    with runs.batch_upload(force=True) as batch:
        batch.put_directory(str(MAIN_DATA_LOCAL), "/main/data/main")
        batch.put_directory(str(MAIN_RESULTS_LOCAL), "/main/results/main")
    print("uploaded data/main and results/main -> cs621-runs:/main")


@app.local_entrypoint()
def start(stage: str = "all", tag: str = "final", n_per_split: int = 700, sweep: bool = False):
    """Run every stage (--stage all) or one stage. The test run: --tag test --n-per-split 5.

    With --tag test the O1 sweep uses only 2 tasks per split."""
    limit = 2 if tag == "test" else 0
    if stage == "all":
        pipeline.remote(tag, n_per_split, sweep, limit)
    elif stage == "data":
        data.remote(tag, n_per_split)
    elif stage == "sweep":
        STAGES["sweep"].remote(tag, limit)
    elif stage in STAGES:
        STAGES[stage].remote(tag)
    else:
        raise SystemExit(f"unknown stage {stage!r}; choose all or one of {sorted(STAGES)}")

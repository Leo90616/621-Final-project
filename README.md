# Retrieval-Augmented Repository Context for LLM Code Generation

Artifact for the CS621 final project by Diego Chiang and Jiahao Han (UMass Amherst).

The project asks whether **better retrieval of cross-file code leads to better code completion**.
On **RepoBench-Python v1.1** it measures:

* **Retrieval (RepoBench-R).** Seven methods rank each task's candidate cross-file snippets:
  random, Jaccard, edit similarity, BM25, UniXcoder, CodeBERT and a hybrid (BM25 + UniXcoder
  with reciprocal rank fusion). Scores are **Hit@1/3/5** and **MRR**.
* **Completion (RepoBench-P).** The top-ranked snippets are placed in a prompt with a **fixed
  token budget**. A **fixed model** (`deepseek-coder-1.3b-base`, greedy decoding) then writes
  the next line, which is scored against the real next line by **exact match (EM)** and
  **edit similarity (ES)**. The retrieval method is the only thing that changes between
  conditions.

Everything in the paper can be checked in about a minute, without a GPU:

```bash
git clone https://github.com/Leo90616/621-Final-project.git repo-rag-codegen && cd repo-rag-codegen
./verify.sh          # expected last line: VERIFY PASSED: ...
```

---

## Contents

1. [What the artifact contains](#1-what-the-artifact-contains)
2. [Main results and where to find them](#2-main-results-and-where-to-find-them)
3. [Requirements, versions and setup](#3-requirements-versions-and-setup)
4. [Data](#4-data)
5. [Experimental settings](#5-experimental-settings)
6. [How to reproduce](#6-how-to-reproduce)
7. [Constraints on full reproduction](#7-constraints-on-full-reproduction)
8. [Expected outputs](#8-expected-outputs)
9. [Troubleshooting](#9-troubleshooting)
10. [AI assistance](#10-ai-assistance)
11. [References](#11-references)

---

## 1. What the artifact contains

```
README.md               this file
verify.sh               one-command verification without a GPU (section 6A)
modal_run.py            the final experiment on Modal, one H100 (section 6B)
pyproject.toml          package rrc and its dependencies
requirements.txt        same as pip install -e ".[data,dense,dev]"

src/rrc/                the experiment code
  data.py               loads RepoBench, stratified sampling, query construction
  retrievers.py         random, Jaccard, edit, BM25, dense (UniXcoder / CodeBERT), hybrid (RRF)
  prompts.py            prompt format and token budget
  controls.py           the different-repository control (other_repo)
  llm.py                model backends: Hugging Face transformers, Ollama; on-disk cache
  metrics.py            Hit@k, MRR, EM, ES, bootstrap CIs, McNemar test, Holm, power analysis
  codetok.py            code tokenizer (BM25 terms) and token counting
scripts/
  prepare_data.py       download RepoBench-Python v1.1 and sample the tasks
  run_retrieval.py      rank candidates with every method; Hit@k and MRR
  run_generation.py     build prompts, run the model, score EM / ES (or --dry-run: prompts only)
  reuse_predictions.py  copy answers from an earlier run when the prompt is identical
  analyze.py            report for one run (tables, significance tests, figures)
  final_report.py       the final report used in the paper
  verify_results.py     the checks run by verify.sh
  poster_figures.py     figures for the poster
  check_env.py          checks a local setup (Python, packages, Ollama)
  pilot.sh, main_experiment.sh   laptop versions of the pilot and the midterm run
colab/                  Google Colab notebooks (midterm run; final run on Colab as an alternative)
tests/                  44 offline tests (pytest; one needs PyTorch and is skipped without it)

data/                   the sampled tasks (RepoBench records, JSON lines)
  main/                 midterm run: 200 + 200 cross-file tasks, 100 in-file tasks
  large/                final run: 700 + 700 cross-file tasks (includes the midterm's 400)
results/
  main/                 midterm run: retrieval + generation at budgets 1024, 2048, 4096
  large/                final run: retrieval + generation at 2048, 7 conditions incl. other_repo
  budget_fixed/         final run: budget sweep with in-file code fixed at 512 tokens
  final/report/         the final report: report.md, one CSV per table, figures
poster/                 poster and presentation script (PDF and HTML) and their figures
```

**About the folder names.** `main` is the code's internal name for the **earlier 500-task run
(midterm)**; it is *not* the headline result. The headline results come from the **final run**
(`large/`, `budget_fixed/`). The names stay as they are because the scripts and `config.json`
files refer to them.

| Run | Tasks | Where it ran | Folders | Used in the paper for |
|---|---|---|---|---|
| **Final run** | 1,400 cross-file | Modal, 1 × H100 | `data/large`, `results/large`, `results/budget_fixed` | all headline results: retrieval quality, completion accuracy, other-repository control, fixed-in-file budget sweep |
| Midterm run | 400 cross-file + 100 in-file | Google Colab, GPU runtime | `data/main`, `results/main` | in-file control; budget sweep with the in-file cap at half the budget |
| Final report | — | any CPU | `results/final/report` | every table and figure, built from the two runs above |

---

## 2. Main results and where to find them

All numbers are in `results/final/report/report.md`. Each table there is also a CSV in the same
folder. Final run: 1,400 cross-file tasks, budget 2,048 tokens.

| Finding | Number | File |
|---|---|---|
| EM without retrieval | 22.29% | `generation_cross-file.csv` |
| EM with BM25 / dense / hybrid / oracle | 27.50 / 27.21 / 27.64 / 28.50% | `generation_cross-file.csv` |
| Retrieval Hit@1: dense / hybrid / BM25 / random | 27.51 / 26.90 / 25.69 / 10.86% | `retrieval_all_cross-file.csv` |
| Ranking quality (method vs random order of the same repository's snippets) | +0.9 to +1.4 pts, not significant after Holm | `decision_table.csv`, `pairwise.csv` |
| This repository's code vs other repositories' code (random vs other_repo) | +3.93 pts [+2.57, +5.36], p < 0.001 | `decision_table.csv` |
| Other repositories' code vs no retrieval | +0.07 pts, not significant | `decision_table.csv` |
| BM25, dense and hybrid | statistically tied; differences above 1.3 pts ruled out | `pairwise.csv`, `power.csv` |
| Budget sweeps (1024 / 2048 / 4096) | see tables | `budget_main.csv`, `budget_fixed_infile.csv` |
| In-file control (retrieval should not help) | no significant gain | `generation_in-file.csv` |

Figures: `fig_retrieval.png`, `fig_generation.png`, `fig_gain_over_none.png`,
`fig_retrieval_to_em.png`, `fig_budget.png`, `fig_budget_fixed_infile.png`,
`fig_gain_decomposition.png`.

---

## 3. Requirements, versions and setup

### 3A. Verification only (no GPU)

* macOS or Linux, Python **3.10 or newer**. The `python3` that ships with macOS is 3.9, so on a
  Mac install a newer one with `brew install python@3.11`.
* Internet the first time only, for pip packages and tiktoken's `cl100k_base` file.
* About 350 MB of disk for `.venv`. PyTorch is not needed.

`verify.sh` creates `.venv` itself (`pip install -e ".[dev]"`). To set it up by hand:

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -e ".[dev]"
```

Versions used for the verification run that passed (macOS 15.7, Apple silicon):

| Package | Version |
|---|---|
| Python | 3.12.13 |
| numpy / pandas / scipy | 2.5.5 / 3.1.2 / 1.18.1 |
| matplotlib / tabulate | 3.11.2 / 0.10.0 |
| rapidfuzz / tiktoken | 4.0.1 / 0.14.0 |
| pytest | 9.2.0 |

### 3B. Full experiment

* Everything in 3A plus `pip install -e ".[data,dense,dev]"`, which adds `datasets`, `torch`
  and `transformers`.
* A GPU. Both reported runs used CUDA GPUs; see the table in section 1.
* For the final run on Modal: a Modal account and the client, `pip install modal` then
  `modal setup`. Version 1.7.0 was used. `modal setup` stores the login in `~/.modal.toml`,
  outside the repository; the artifact contains no keys or tokens.

| Component | Setting |
|---|---|
| Model | `deepseek-ai/deepseek-coder-1.3b-base` (Hugging Face), float16, greedy, at most 64 new tokens |
| Dense encoders | `microsoft/unixcoder-base`, `microsoft/codebert-base` |
| Token counting for the budget | tiktoken `cl100k_base` (the unit of RepoBench's length levels) |
| Modal image (final run) | Debian slim, Python 3.11, `torch>=2.4`, `transformers>=4.45,<5`, `datasets>=2.18`, other packages as in `pyproject.toml` |
| GPU (final run) | `H100!`: always an H100, never upgraded to an H200, so every answer comes from one GPU type |
| Batch size (final run) | 32 prompts at budgets up to 2,048 tokens; 16 at 4,096 |

Modal installs the packages when it builds the image, from the version ranges above, so exact
versions were not recorded for the GPU runs. Greedy decoding is deterministic for a given
library version and GPU. A different torch, transformers or GPU version can change a small
number of completions. Section 7 explains why this does not affect what can be verified.

**Local alternative (Mac, no Modal).** Install Ollama from <https://ollama.com/download>, run
`ollama pull deepseek-coder:1.3b-base`, then `python scripts/check_env.py`. Every line should say
`[ok]`. This is the same model, but the reported runs used the Hugging Face backend
(`--backend hf`).

---

## 4. Data

* Source: **RepoBench-Python v1.1** on Hugging Face, `tianyang/repobench_python_v1.1`
  (Liu et al., 2024). Its repositories were created October–December 2023, after the
  repositories DeepSeek-Coder was trained on (created before February 2023; Guo et al., 2024),
  which limits training-data contamination.
* **The sampled tasks are included** in `data/main` and `data/large`, so nothing needs to be
  downloaded to verify or rerun the experiment.
* To sample them again from the dataset, which `prepare_data.py` downloads on first use (about
  0.5 GB):

```bash
# midterm run: 200 per cross-file split + 100 in-file (as in scripts/main_experiment.sh)
python scripts/prepare_data.py --n-per-split 200 --levels 4k 8k 12k 16k \
    --splits cross_file_first cross_file_random --out data/main
python scripts/prepare_data.py --n-per-split 100 --levels 4k 8k 12k 16k --splits in_file --out data/main
# final run: 700 per cross-file split
python scripts/prepare_data.py --n-per-split 700 --levels 4k 8k 12k 16k \
    --splits cross_file_first cross_file_random --out data/large
```

Sampling is stratified over the length levels 4k–16k with **seed 42**, as recorded in
`data/*/meta.json`. The 2k level is left out because at 2k every candidate fits a 2k budget, so
retrieval could only reorder the context. The dataset revision is not pinned; if the Hugging Face
copy changes, a new sample can differ, and the included files remain the reference.

---

## 5. Experimental settings

Every run writes all its settings to `config.json` next to its results.

| Choice | Setting | Where |
|---|---|---|
| Retrieval unit | RepoBench's own candidate snippets for each task (`context`); gold = `gold_snippet_index` | `rrc/data.py` |
| Query | last **3** lines of the in-file code before the target line | `--keep-lines` |
| Difficulty | easy = 5–9 candidates, hard = 10+; tasks with fewer than 5 candidates are not scored for retrieval | `--min-candidates` |
| Random | uniform shuffle, **seed 0**, metrics averaged over **100** repeats | `--seed`, `--random-repeats` |
| Lexical | Jaccard and difflib edit ratio over code tokens | `rrc/retrievers.py` |
| BM25 | Okapi, k1 = 1.2, b = 0.75, identifier + sub-word terms | `BM25Retriever` |
| Dense | UniXcoder (and CodeBERT), mean-pooled, cosine similarity | `HFEncoder` |
| Hybrid | reciprocal rank fusion of BM25 + UniXcoder, k = 60 | `HybridRetriever` |
| Budget | whole prompt ≤ **2,048** cl100k tokens; in-file part ≤ 1,024; the rest is filled with snippets in rank order | `rrc/prompts.py` |
| Budget sweeps | midterm: 1,024 / 2,048 / 4,096 with in-file cap = half the budget; final: the same budgets with in-file cap fixed at 512 | `--budget`, `--infile-max` |
| Prompt | RepoBench format (below); top-ranked snippet placed next to the in-file code | `rrc/prompts.py`, `--order` |
| Decoding | greedy (no sampling, so no generation seed), 64 new tokens, first non-comment line kept | `rrc/llm.py`, `rrc/metrics.py` |
| Scoring | EM = whitespace-insensitive exact match (equal to Pass@1 with greedy decoding; nothing is executed); ES = rapidfuzz ratio | `rrc/metrics.py` |
| Control | `other_repo`: candidate snippets of tasks from *other* repositories, cross-file tokens capped at the `random` prompt's for the same task; donor order **seed 0** | `rrc/controls.py`, `--control-seed` |
| Statistics | 95% percentile bootstrap CIs (10,000 resamples, **seed 0**); exact McNemar test on paired outcomes; Holm correction within pre-set families; McNemar power analysis (Connor, 1987) | `rrc/metrics.py`, `final_report.py` |

**Conditions.** `none` (no cross-file code), `random`, `jaccard` (midterm only), `bm25`, `dense`,
`hybrid`, `oracle` (gold snippet first, then BM25 order: the upper bound for perfect retrieval)
and `other_repo` (final run only). The **in-file split** is a control where retrieval should not
help.

**Prompt** (no instruction text; the base model continues the code):

```
# Repo Name: <repo>
# Path: <path of a retrieved snippet>
<snippet>
... (as many snippets as fit the budget, most relevant last)

# Path: <current file>
<import statements>
<in-file code up to the target line>
```

**Compute budget used.**

| Run | Model calls | Wall time |
|---|---|---|
| Final run, budget 2,048 (Modal, H100) | 9,800 | 18 min |
| Final run, fixed-in-file sweep (Modal, H100) | 3 × 1,600 | 8 min |
| Midterm run, budgets 1,024 / 2,048 / 4,096 (Colab GPU) | 2,000 + 3,500 + 2,000 | 1 h 45 min |

These times cover generation only. Retrieval, including the dense encoders, takes a few minutes
on a GPU. Each folder's `config.json` holds `wall_seconds`, and each prediction row holds
`latency_s`.

---

## 6. How to reproduce

Three levels, from fastest to most complete. **6A is the one we recommend for checking the
paper.**

### 6A. Verify every reported number, without a GPU (about 1 minute)

```bash
./verify.sh
```

`verify.sh` creates `.venv` if needed, runs the 44 offline tests, then runs
`scripts/verify_results.py`, which checks every step around the model against the saved files:

| Step | What it does | Expected |
|---|---|---|
| Tests | `pytest` | 43 passed, 1 skipped (needs PyTorch) |
| Retrieval | reruns random, Jaccard, edit and BM25 on `data/main` and `data/large`; compares every ranking and per-task Hit@k / RR; recomputes Hit@k / RR of the saved dense and hybrid rankings | 7,600 / 7,600 rankings identical; 3,801 / 3,801 dense / hybrid rows agree |
| Prompts | rebuilds every prompt of all 7 generation folders with the settings in their `config.json` (`--dry-run`, no model) | 22,100 / 22,100 prompts match |
| Scoring | re-scores every saved model output: extracted line, reference line from the dataset, EM, ES | 0 mismatches |
| Report | reruns `final_report.py` and compares all 13 CSV tables and `report.md` with `results/final/report` | all identical |

For prompts, the final run (`large/`, `budget_fixed/`) saved a SHA-1 hash of each prompt, so
these prompts are shown to be byte-identical. The midterm run (`main/`) was made before hashes
were saved; there, each rebuilt prompt is compared on its token counts, number of snippets,
truncation and gold-snippet position.

The report comparison ignores row order, because newer pandas versions can list tied rows in a
different order. Figures are regenerated in `results/verify/report/` but not compared byte for
byte, since PNG bytes depend on the matplotlib version.

The script prints `[PASS]` or `[FAIL]` for each check and exits with status 1 if any check fails.
Its scratch output goes to `results/verify/`, which git ignores.

To rebuild only the report and figures by hand:

```bash
python scripts/final_report.py --retrieval results/large/retrieval --generation results/large/gen_2048 \
    --data data/large --main results/main --fixed-sweep results/budget_fixed --out results/final/report
```

### 6B. Rerun the final experiment on Modal (GPU, about 40 minutes)

This is how the headline results were produced. `modal_run.py` runs the scripts in `scripts/`
and `src/` unchanged, generates every completion fresh, and keeps data and results on a Modal
Volume (`cs621-runs`) so a preempted job resumes where it stopped.

```bash
pip install modal && modal setup                   # once: log in
modal run modal_run.py::upload                     # once: send data/main + results/main (needed
                                                   #   for the fixed-in-file sweep and the report)
modal run modal_run.py::start --tag test --n-per-split 5 --sweep   # optional 5-task smoke test
modal run --detach modal_run.py::start --sweep     # the final run: data, retrieval, prompt check,
                                                   #   generation, fixed-in-file sweep, report
mkdir -p modal_out && modal volume get cs621-runs /final modal_out/   # download the results
```

The stages are `data` → `retrieval` → `dryrun` (checks that `other_repo` prompts match `random`
in size) → `generate` → `sweep` → `report`. A single stage can be rerun with `--stage <name>`.
The results arrive in `modal_out/final/{data,results}/` with the same layout as `data/` and
`results/` here. To check them against the paper, copy them over the repository's folders and
run `./verify.sh`, or compare `modal_out/final/results/final/report/` with
`results/final/report/`.

### 6C. Rerun on Google Colab or a laptop

* **Colab** (used for the midterm run). `colab/CS621_RepoBench_Colab.ipynb` runs the pilot, the
  midterm run (500 tasks, three budgets), the final run and the report, saving everything in
  Google Drive so a dropped session loses nothing.
  1. Zip the repository as `repo-rag-codegen.zip`, with the top folder named `repo-rag-codegen`
     (`zip -r repo-rag-codegen.zip repo-rag-codegen -x '*/.venv/*' '*/.git/*'`).
  2. Upload the zip to **My Drive → Colab Notebooks**, open the notebook in Colab and choose
     **Runtime → Change runtime type → T4 GPU**.
  3. Run the cells from top to bottom. After a disconnect, rerun the four Setup cells and then
     the cell that stopped.

  `colab/CS621_Final_Run.ipynb` holds only the final run. To save GPU time, it copies the
  midterm run's answers for prompts that are identical (`reuse_predictions.py`). Colab's free
  GPU is much slower than an H100, so plan several sessions for 1,400 tasks.

* **Laptop** (Apple silicon or CUDA; Ollama or `--backend hf`):

```bash
bash scripts/pilot.sh                   # 10 tasks per split, 10–30 min; report in results/pilot/report/
N=200 bash scripts/main_experiment.sh   # the midterm run; several hours on a laptop
```

The final run, step by step (each script has `--help`):

```bash
python scripts/prepare_data.py --n-per-split 700 --levels 4k 8k 12k 16k \
    --splits cross_file_first cross_file_random --out data/large
python scripts/run_retrieval.py --data data/large --out results/large/retrieval \
    --methods random jaccard edit bm25 dense dense-codebert hybrid
python scripts/run_generation.py --data data/large --rankings results/large/retrieval/rankings.jsonl \
    --out results/large/gen_2048 --budget 2048 --infile-max 1024 --backend hf \
    --model deepseek-ai/deepseek-coder-1.3b-base \
    --conditions none random bm25 dense hybrid oracle other_repo
for B in 1024 2048 4096; do
  python scripts/run_generation.py --data data/main --rankings results/main/retrieval/rankings.jsonl \
      --out results/budget_fixed/gen_$B --budget $B --infile-max 512 --backend hf \
      --model deepseek-ai/deepseek-coder-1.3b-base \
      --conditions none random bm25 oracle --splits cross_file_first cross_file_random
done
python scripts/final_report.py --retrieval results/large/retrieval --generation results/large/gen_2048 \
    --data data/large --main results/main --fixed-sweep results/budget_fixed --out results/final/report
```

Write new runs to new folders, for example `--out results/rerun/...`, to keep the saved
results for comparison. Generation caches model calls in `results/llm_cache.sqlite` and resumes
where it stopped, so it can be interrupted and restarted.

---

## 7. Constraints on full reproduction

* **GPU and cost.** The model's completions need a GPU: about 30 minutes on an H100 for the
  final run, plus about 2 hours on Colab for the midterm run. Modal is a paid service, and
  Colab's free GPUs are not always available and limit session length. This is why the
  artifact includes every model output and why `verify.sh` (6A) is the recommended check.
* **What 6A cannot check.** Generating the completions themselves and computing the dense
  (UniXcoder / CodeBERT) and hybrid rankings both need PyTorch and the models. 6A checks
  everything else: every prompt the model saw, every score computed from its answers, the
  lexical rankings, the dense / hybrid metrics from the saved rankings, and every reported table.
* **Bit-exact completions.** Greedy decoding is deterministic on a fixed software and hardware
  stack. On a different GPU type or torch / transformers version, float16 rounding can change
  which token wins a near-tie, so a few completions may differ and EM may move by a fraction of
  a point. The saved
  `predictions.jsonl` files are the record of the reported runs.
* **External services.** RepoBench and the models are downloaded from Hugging Face. If they
  become unavailable, the included `data/` still supports 6A in full.

---

## 8. Expected outputs

```
results/<run>/retrieval/rankings.jsonl     full ranking per task and method (reused for generation)
results/<run>/retrieval/per_task.csv       Hit@1/3/5 and reciprocal rank per task × method
results/<run>/retrieval/summary.csv        by split × difficulty
results/<run>/retrieval/config.json        settings and time per method
results/<run>/gen_<budget>/predictions.jsonl   per task × condition: prompt statistics, prompt hash,
                                               raw model output, extracted line, reference, EM, ES
results/<run>/gen_<budget>/summary.csv     EM / ES by split × condition
results/<run>/gen_<budget>/config.json     settings, model, wall time
results/large/dry_run/dry_run.csv          prompt sizes of none / random / other_repo (control check)
results/final/report/report.md             the final report: answers, decision table, power analysis,
                                           retrieval, completion, budget sweeps, in-file control,
                                           data checks, worked examples
results/final/report/*.csv, fig_*.png      one CSV per table; 7 figures
```

A successful `./verify.sh` ends with:

```
VERIFY PASSED: every saved ranking, prompt, score and report table was reproduced.
Done in 68 s. Scratch output: results/verify/
```

The time depends on the machine and includes creating `.venv` the first time.

---

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Python 3.10 or newer is required` | `brew install python@3.11`, or set `PYTHON=/path/to/python3.11 ./verify.sh` |
| `verify.sh` fails while installing packages | delete `.venv` and run it again with internet access |
| tiktoken cannot download `cl100k_base` | allow internet once; it is then cached |
| `Ollama not reachable` | open the Ollama app, or run `ollama serve` in another terminal |
| `model ... not found` (Ollama) | `ollama pull deepseek-coder:1.3b-base` |
| Dense retrieval is slow, or MPS errors | add `--device cpu` to `run_retrieval.py` |
| `WARNING: ... reached num_ctx` | a prompt was longer than the model window; raise `num_ctx` in `rrc/llm.py:build_generator` |
| Modal: `the main-run results are missing` | run `modal run modal_run.py::upload` first |

---

## 10. AI assistance

We used Claude Code (Anthropic; Claude Opus models) as a coding assistant that supported us in
completing the implementation. With its support, we:

* implemented and refactored the experiment code in `src/rrc/` and `scripts/`;
* built the analysis and report scripts (`analyze.py`, `final_report.py`);
* packaged this artifact: retrieved the final run's results from Modal, created the verification
  scripts (`verify.sh`, `scripts/verify_results.py`) and wrote this README.

The research question, experimental design (retrieval methods, budgets, the different-repository
control, statistical tests), the experiment runs and the interpretation of the results are our
own. We reviewed all code and text produced with AI support. The code is checked by the offline
test suite, and every reported number is reproduced from the saved outputs by `./verify.sh`
(section 6A). The authors are responsible for all content.

---

## 11. References

* Liu, T., Xu, C., & McAuley, J. (2024). RepoBench: Benchmarking repository-level code
  auto-completion systems. *ICLR 2024.* <https://arxiv.org/abs/2306.03091>
* Guo, D., Zhu, Q., Yang, D., et al. (2024). DeepSeek-Coder: When the large language model meets
  programming. *arXiv:2401.14196.*
* Robertson, S., & Zaragoza, H. (2009). The probabilistic relevance framework: BM25 and beyond.
  *Foundations and Trends in Information Retrieval, 3*(4), 333–389.
* Guo, D., Lu, S., Duan, N., Wang, Y., Zhou, M., & Yin, J. (2022). UniXcoder: Unified cross-modal
  pre-training for code representation. *ACL 2022.*
* Feng, Z., et al. (2020). CodeBERT: A pre-trained model for programming and natural languages.
  *Findings of EMNLP 2020.*
* Cormack, G. V., Clarke, C. L. A., & Büttcher, S. (2009). Reciprocal rank fusion outperforms
  Condorcet and individual rank learning methods. *SIGIR 2009.*
* Connor, R. J. (1987). Sample size for testing differences in proportions for the paired-sample
  design. *Biometrics, 43*(1), 207–211.

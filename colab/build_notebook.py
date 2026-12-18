"""Builds both Colab notebooks from one set of cell sources.

    python colab/build_notebook.py
writes colab/CS621_RepoBench_Colab.ipynb (the whole project: pilot, main run, final run) and
colab/CS621_Final_Run.ipynb (only the final run, for a Drive folder that already has the main run)
"""

from pathlib import Path

import nbformat as nbf

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------- cells

INTRO = """
# CS621: Retrieval-Augmented Repository Context on RepoBench-Python

Runs the whole experiment from the formal proposal on Google Colab. It ranks cross-file snippets
with random, Jaccard, edit similarity, BM25, UniXcoder, CodeBERT and hybrid retrieval (RepoBench-R),
then has `deepseek-coder-1.3b-base` complete the next line under a fixed token budget (RepoBench-P).

**Before you start**
1. **Runtime → Change runtime type → T4 GPU.** It is part of the free tier, when Colab has one
   available. Without a GPU every step still works, but each model call takes 30–60 s instead
   of under a second, so the settings cell shrinks the run.
2. Upload **`repo-rag-codegen.zip`** to Google Drive, into **My Drive → Colab Notebooks**.
   A teammate using a shared folder should right-click it and choose **Organize → Add shortcut** to My Drive.
3. Run the cells from top to bottom.

**If Colab disconnects:** everything is saved in your Drive folder. Reconnect, run the four
**Setup** cells again, then rerun the step that stopped. Finished work is skipped.

**Updating the code:** upload a newer `repo-rag-codegen.zip` to the same folder and run Setup.
The newest version is unpacked over the code; `data/` and `results/` are never touched.
"""

SETUP = """
# 1. Connect Google Drive; unpack the project, or update its code from a newer zip
from google.colab import drive
drive.mount('/content/drive')

import os, re, zipfile, pathlib
BASE = pathlib.Path('/content/drive/MyDrive/Colab Notebooks')   # change this if your folder is elsewhere
PROJECT = BASE / 'repo-rag-codegen'

def code_version(text):
    m = re.search(r'__version__ = "([^"]+)"', text)
    return tuple(int(x) for x in m.group(1).split('.')) if m else (0,)

# Drive renames re-uploads to "repo-rag-codegen (1).zip", so look at every copy and take the newest
zips = []
for zp in BASE.glob('repo-rag-codegen*.zip'):
    with zipfile.ZipFile(zp) as z:
        zips.append((code_version(z.read('repo-rag-codegen/src/rrc/__init__.py').decode()), zp))
init = PROJECT / 'src/rrc/__init__.py'
current = code_version(init.read_text()) if init.exists() else (0,)
if zips and max(zips)[0] > current:
    new_version, zp = max(zips)
    with zipfile.ZipFile(zp) as z:
        for name in z.namelist():   # code only: data/ and results/ in Drive are never overwritten
            if not name.startswith(('repo-rag-codegen/data/', 'repo-rag-codegen/results/')):
                z.extract(name, BASE)
    print(f'code updated from {zp.name}:', '.'.join(map(str, current)), '->', '.'.join(map(str, new_version)))
assert PROJECT.exists(), f'Upload repo-rag-codegen.zip to {BASE} first'
os.chdir(PROJECT)
print('Working in', PROJECT, '| code version', '.'.join(map(str, code_version(init.read_text()))))
"""

INSTALL = """
# 2. Install the project (about 1 minute; pip may print dependency warnings, which are harmless)
!pip install -q -e ".[data,dev]"
"""

CHECK = """
# 3. Check the environment: GPU, Hugging Face access, packages
!python scripts/check_env.py --backend hf
"""

SETTINGS = """
# 4. Settings and a helper. The defaults depend on whether a GPU is attached.
import torch
GPU = torch.cuda.is_available()
print('GPU:', torch.cuda.get_device_name(0) if GPU else 'none (CPU only)')

MODEL = 'deepseek-ai/deepseek-coder-1.3b-base'
CACHE = '/content/llm_cache.sqlite'   # fast local disk; resuming relies on the files in Drive
ALL_CONDITIONS = 'none random jaccard bm25 dense hybrid oracle'
SWEEP_CONDITIONS = 'none bm25 dense hybrid oracle'
REUSE_CONDITIONS = 'none random bm25 dense hybrid oracle'      # final run: copied from the main run
FINAL_CONDITIONS = REUSE_CONDITIONS + ' other_repo'             # + the different-repository control
FIXED_INFILE, FIXED_BUDGETS = 512, [1024, 2048, 4096]           # optional sweep, in-file code fixed
FIXED_CONDITIONS = 'none random bm25 oracle'
RETRIEVERS = 'random jaccard edit bm25 dense dense-codebert hybrid'
LEVELS = '4k 8k 12k 16k'

if GPU:
    PILOT_N, PILOT_BUDGETS, PILOT_CONDITIONS = 10, [1024, 2048], ALL_CONDITIONS
    MAIN_N, MAIN_IN_FILE, SWEEP_BUDGETS = 200, 100, [1024, 4096]
    LARGE_N = 700   # final run: cross-file tasks per split (1,400 in total)
else:
    # CPU only: about 30-60 s per model call, so keep the run small enough for one session
    PILOT_N, PILOT_BUDGETS, PILOT_CONDITIONS = 5, [2048], SWEEP_CONDITIONS
    MAIN_N, MAIN_IN_FILE, SWEEP_BUDGETS = 15, 5, []
    LARGE_N = 0     # the final run needs a GPU

def gen_calls(n_cross, n_in_file, n_conditions):
    return (n_cross + n_in_file) * n_conditions

from glob import glob
from IPython.display import Markdown, Image, display

def show_report(run, gen_dirs, main_budget=None):
    extra = f'--main-budget {main_budget}' if main_budget else ''
    gens = ' '.join(gen_dirs)
    !python scripts/analyze.py --retrieval results/{run}/retrieval --generation {gens} \\
        --out results/{run}/report {extra} > /dev/null
    text = open(f'results/{run}/report/report.md').read().split('## Figures')[0]
    display(Markdown(text))
    for f in sorted(glob(f'results/{run}/report/fig_*.png')):
        display(Image(f, width=720))

print(f'pilot: {PILOT_N} tasks per split, budgets {PILOT_BUDGETS}')
print(f'main:  {MAIN_N} tasks per cross-file split + {MAIN_IN_FILE} in-file, sweep budgets {SWEEP_BUDGETS}')
print(f'final: {LARGE_N} tasks per cross-file split')
"""

# The final-run notebook only needs these
SETTINGS_FINAL = """
# 3. Settings for the final run
import torch
assert torch.cuda.is_available(), 'The final run needs a GPU: Runtime > Change runtime type > T4 GPU'
print('GPU:', torch.cuda.get_device_name(0))
MODEL = 'deepseek-ai/deepseek-coder-1.3b-base'
CACHE = '/content/llm_cache.sqlite'   # fast local disk; resuming relies on the files in Drive
LARGE_N, LEVELS = 700, '4k 8k 12k 16k'
REUSE_CONDITIONS = 'none random bm25 dense hybrid oracle'      # copied from the main run where identical
FINAL_CONDITIONS = REUSE_CONDITIONS + ' other_repo'             # + the different-repository control
FIXED_INFILE, FIXED_BUDGETS = 512, [1024, 2048, 4096]           # optional sweep, in-file code fixed
FIXED_CONDITIONS = 'none random bm25 oracle'
RETRIEVERS = 'random jaccard edit bm25 dense dense-codebert hybrid'
for need in ('data/main/cross_file_first.jsonl', 'results/main/gen_2048/predictions.jsonl'):
    if not os.path.exists(need):
        print(f'NOTE: {need} is missing, so nothing can be reused from the main run; '
              'everything will be generated (about 1.5 hours more).')
"""

PILOT_MD = """
## Step 1: Pilot

10 tasks per split (5 without a GPU). This checks every part of the pipeline end to end and
measures how long a model call takes, which tells you how big the main run can be.
"""

PILOT = [
    """
# 1a. Download RepoBench-Python and keep a small stratified sample
if not os.path.exists('data/pilot/in_file.jsonl'):
    !python scripts/prepare_data.py --n-per-split {PILOT_N} --levels {LEVELS} --out data/pilot
else:
    print('data/pilot already exists')
""",
    """
# 1b. RepoBench-R: rank every task's candidate snippets with every retriever (a few minutes)
if not os.path.exists('results/pilot/retrieval/rankings.jsonl'):
    !python scripts/run_retrieval.py --data data/pilot --out results/pilot/retrieval --methods {RETRIEVERS}
else:
    print('pilot retrieval already done')
""",
    """
# 1c. Dry run: prompt sizes and how often the correct snippet fits in the budget (no model calls)
!python scripts/run_generation.py --data data/pilot --rankings results/pilot/retrieval/rankings.jsonl \\
    --out results/pilot/gen_2048 --budget 2048 --infile-max 1024 --conditions {PILOT_CONDITIONS} --dry-run
""",
    """
# 1d. RepoBench-P: generate the next line for every task and condition (resumable)
for B in PILOT_BUDGETS:
    !python scripts/run_generation.py --data data/pilot --rankings results/pilot/retrieval/rankings.jsonl \\
        --out results/pilot/gen_{B} --budget {B} --infile-max {B // 2} \\
        --backend hf --model {MODEL} --cache "{CACHE}" --conditions {PILOT_CONDITIONS}
""",
    """
# 1e. Report: tables, significance tests and figures
show_report('pilot', [f'results/pilot/gen_{B}' for B in PILOT_BUDGETS])
""",
    """
# 1f. How long will the main run take? (based on the pilot's measured speed)
import pandas as pd
B = max(PILOT_BUDGETS)
p = pd.read_json(f'results/pilot/gen_{B}/predictions.jsonl', lines=True)
fresh = p[~p['cached']]
if len(fresh):
    sec = fresh['latency_s'].mean()
    calls = gen_calls(2 * MAIN_N, MAIN_IN_FILE, len(ALL_CONDITIONS.split())) + \\
            len(SWEEP_BUDGETS) * gen_calls(2 * MAIN_N, 0, len(SWEEP_CONDITIONS.split()))
    print(f'{sec:.2f} s per completion at budget {B}')
    print(f'main run: {calls} completions = about {calls * sec / 3600:.1f} hours of model time')
    print('Change MAIN_N in the settings cell if that is too long.')
else:
    print('All pilot answers came from the cache, so there is no timing to measure.')
""",
]

MAIN_MD = """
## Step 2: Main experiment

The same steps on a larger sample. On a T4, the default (200 tasks per cross-file split, 100 in-file
control tasks) takes roughly 1–2 hours of model time. The pilot's estimate above is more accurate.
Free sessions can end early: if that happens, rerun Setup and then the cell that stopped.
"""

MAIN = [
    """
# 2a. Data: cross-file tasks plus in-file control tasks
if not os.path.exists('data/main/in_file.jsonl'):
    !python scripts/prepare_data.py --n-per-split {MAIN_N} --levels {LEVELS} --out data/main \\
        --splits cross_file_first cross_file_random
    !python scripts/prepare_data.py --n-per-split {MAIN_IN_FILE} --levels {LEVELS} --out data/main \\
        --splits in_file
else:
    print('data/main already exists')
""",
    """
# 2b. Retrieval
if not os.path.exists('results/main/retrieval/rankings.jsonl'):
    !python scripts/run_retrieval.py --data data/main --out results/main/retrieval --methods {RETRIEVERS}
else:
    print('main retrieval already done')
""",
    """
# 2c. Main comparison: every condition at the 2048-token budget from the proposal (resumable)
!python scripts/run_generation.py --data data/main --rankings results/main/retrieval/rankings.jsonl \\
    --out results/main/gen_2048 --budget 2048 --infile-max 1024 \\
    --backend hf --model {MODEL} --cache "{CACHE}" --conditions {ALL_CONDITIONS}
""",
    """
# 2d. Budget sweep for analysis question 3 (cross-file tasks, key conditions; resumable)
for B in SWEEP_BUDGETS:
    !python scripts/run_generation.py --data data/main --rankings results/main/retrieval/rankings.jsonl \\
        --out results/main/gen_{B} --budget {B} --infile-max {B // 2} \\
        --backend hf --model {MODEL} --cache "{CACHE}" --conditions {SWEEP_CONDITIONS} \\
        --splits cross_file_first cross_file_random
""",
    """
# 2e. Main-run report (also saved in Drive: Colab Notebooks/repo-rag-codegen/results/main/report/)
show_report('main', [f'results/main/gen_{B}' for B in sorted(SWEEP_BUDGETS + [2048])], main_budget=2048)
""",
]

FINAL_MD = """
## Final run: 1,400 tasks and the different-repository control

The main run (400 cross-file tasks) showed that any cross-file context helps but could not tell
BM25, dense and hybrid apart, and that random snippets give most of the gain. This run answers
both points:

* **1,400 cross-file tasks** (700 per split) at the 2048-token budget, enough to detect gaps of
  about 1.5 points between methods.
* **A new control, `other_repo`:** the prompt gets snippets from *other* repositories, with the
  same number of tokens as the random condition. Compare it with random: if random wins, this
  repository's code helps even unranked; if they tie, the gain comes from adding code at all.

The 400 main-run tasks are part of the sample, and their answers are copied over wherever the
prompt is identical. About 7,400 new completions remain: **roughly 2 hours on a T4.** Every cell
is resumable: after a disconnect, run Setup again, then the cell that stopped.
"""

FINAL = [
    """
# F1. Data: 700 cross-file tasks per split (the main run's 400 tasks are included)
import json
if not os.path.exists('data/large/cross_file_random.jsonl'):
    !python scripts/prepare_data.py --n-per-split {LARGE_N} --levels {LEVELS} --out data/large \\
        --splits cross_file_first cross_file_random
else:
    print('data/large already exists')

def task_ids(folder):
    return {json.loads(line)['id'] for split in ('cross_file_first', 'cross_file_random')
            if os.path.exists(f'{folder}/{split}.jsonl') for line in open(f'{folder}/{split}.jsonl')}
large_ids, main_ids = task_ids('data/large'), task_ids('data/main')
print(f'{len(large_ids)} tasks; {len(main_ids & large_ids)} of the {len(main_ids)} main-run tasks are included')
n_new = len(large_ids - main_ids) * len(REUSE_CONDITIONS.split()) + len(large_ids)
print(f'about {n_new:,} new completions: roughly {n_new * 0.85 / 3600:.1f} hours on a T4')
""",
    """
# F2. Retrieval on the larger sample (about 10 minutes)
if not os.path.exists('results/large/retrieval/rankings.jsonl'):
    !python scripts/run_retrieval.py --data data/large --out results/large/retrieval --methods {RETRIEVERS}
else:
    print('large retrieval already done')
""",
    """
# F3a. Make sure every reused answer had exactly the same prompt (no GPU, a few seconds)
# The main run did not save a fingerprint of each prompt, so F3 can only compare a summary of it
# (token counts, number of snippets, gold position). random and bm25 (and oracle, which starts from
# the bm25 order) rank the same way every time; dense and hybrid use a neural encoder on the GPU,
# where tiny numerical differences can swap two near-tied snippets. This cell compares the main
# run's rankings with the new ones on the shared tasks and leaves out every answer whose ranking
# changed, so F5 generates it again. F3 then copies only from the checked list written here.
import json, shutil
REUSE_SRC = 'results/large/reuse_src'
if not os.path.exists('results/main/gen_2048/predictions.jsonl'):
    print('no main run to reuse; everything will be generated')
elif not os.path.exists('results/main/retrieval/rankings.jsonl'):
    print('NOTE: the main run rankings are missing, so the reuse cannot be checked; '
          'F3 will rely on its prompt-summary comparison alone')
else:
    def load_rankings(path):
        return {r['id']: r['rankings'] for r in map(json.loads, open(path))}
    old = load_rankings('results/main/retrieval/rankings.jsonl')
    new = load_rankings('results/large/retrieval/rankings.jsonl')
    shared = set(old) & set(new)
    changed = {}
    for cond in REUSE_CONDITIONS.split():
        if cond != 'none':
            method = 'bm25' if cond == 'oracle' else cond
            changed[cond] = {i for i in shared if old[i].get(method) != new[i].get(method)}
    print(f'{len(shared)} shared tasks; rankings that differ from the main run:')
    for cond, ids in changed.items():
        unexpected = ids and cond not in ('dense', 'hybrid')
        print(f'  {cond:7s} {len(ids):4d}' + ('   <- unexpected: is the code version right?' if unexpected else ''))
    os.makedirs(REUSE_SRC, exist_ok=True)
    shutil.copy('results/main/gen_2048/config.json', REUSE_SRC)
    dropped = 0
    with open(f'{REUSE_SRC}/predictions.jsonl', 'w') as f:
        for line in open('results/main/gen_2048/predictions.jsonl'):
            row = json.loads(line)
            if row['id'] in changed.get(row['condition'], ()):
                dropped += 1
            else:
                f.write(line)
    print(f'{dropped} main-run answers left out of the reuse; F5 will generate them again')
""",
    """
# F3. Copy the main run's answers for shared tasks (only where the prompt is identical)
# Copies from the list F3a checked; falls back to the main run if F3a could not check it.
src = 'results/large/reuse_src'
if not os.path.exists(f'{src}/predictions.jsonl'):
    src = 'results/main/gen_2048'
if os.path.exists(f'{src}/predictions.jsonl'):
    !python scripts/reuse_predictions.py --src {src} --data data/large \\
        --rankings results/large/retrieval/rankings.jsonl --out results/large/gen_2048 \\
        --conditions {REUSE_CONDITIONS} --budget 2048 --infile-max 1024 --model {MODEL}
else:
    print('no main run to reuse; everything will be generated')
""",
    """
# F4. Check the control before spending GPU time (no model calls, about 1 minute):
# other_repo should hold about as many cross-file tokens as random, and never the gold snippet
!python scripts/run_generation.py --data data/large --rankings results/large/retrieval/rankings.jsonl \\
    --out results/large/dry_run --budget 2048 --infile-max 1024 --conditions none random other_repo --dry-run
""",
    """
# F5. Generate everything that is left (resumable: after a disconnect, rerun Setup and this cell)
!python scripts/run_generation.py --data data/large --rankings results/large/retrieval/rankings.jsonl \\
    --out results/large/gen_2048 --budget 2048 --infile-max 1024 \\
    --backend hf --model {MODEL} --cache "{CACHE}" --conditions {FINAL_CONDITIONS}
""",
]

FIXED_MD = """
## Optional: budget sweep with the in-file code fixed (about 1 hour)

Skip this if you are short on GPU time; the final report works without it. In the main run's
budget sweep the in-file code was capped at half the budget, so a bigger budget meant more of the
current file *and* more retrieved code. Here the in-file code is capped at 512 tokens at every
budget, so only the room for retrieved snippets grows. It runs on the main run's 400 cross-file
tasks; the budget-1024 answers are copied from the main run where identical.
"""

FIXED = [
    """
# O1. Budget sweep with the in-file code fixed at 512 tokens (resumable)
if os.path.exists('results/main/gen_1024/predictions.jsonl'):
    !python scripts/reuse_predictions.py --src results/main/gen_1024 --data data/main \\
        --rankings results/main/retrieval/rankings.jsonl --out results/budget_fixed/gen_1024 \\
        --conditions {FIXED_CONDITIONS} --budget 1024 --infile-max {FIXED_INFILE} --model {MODEL}
for B in FIXED_BUDGETS:
    !python scripts/run_generation.py --data data/main --rankings results/main/retrieval/rankings.jsonl \\
        --out results/budget_fixed/gen_{B} --budget {B} --infile-max {FIXED_INFILE} \\
        --backend hf --model {MODEL} --cache "{CACHE}" --conditions {FIXED_CONDITIONS} \\
        --splits cross_file_first cross_file_random
""",
]

REPORT_MD = """
## Final report and download

Builds `results/final/report/` (report.md, CSV tables, figures) from the final run, the main
run's budget sweep and in-file control, and the optional sweep if you ran it. Then downloads a
zip to send back.
"""

REPORT = [
    """
# R1. Final report (also saved in Drive: results/final/report/)
from glob import glob
from IPython.display import Markdown, Image, display
fixed = '--fixed-sweep results/budget_fixed' if glob('results/budget_fixed/gen_*/predictions.jsonl') else ''
!python scripts/final_report.py --retrieval results/large/retrieval --generation results/large/gen_2048 \\
    --data data/large --main results/main {fixed} --out results/final/report > /dev/null
text = open('results/final/report/report.md').read()
display(Markdown(text.split('## Q1.')[0]))
for f in sorted(glob('results/final/report/fig_*.png')):
    display(Image(f, width=720))
""",
    """
# R2. Download the results to send back (about 20 MB)
!rm -f /content/cs621_final_results.zip
!zip -qr /content/cs621_final_results.zip results/large results/final results/budget_fixed data/large \\
    -x "results/large/dry_run/*"
from google.colab import files
files.download('/content/cs621_final_results.zip')
""",
]

NOTES = """
## Notes

* **Where results live:** `Colab Notebooks/repo-rag-codegen/results/` in your Drive. `report.md`, the CSV
  tables and `fig_*.png` are what go into the paper. `predictions.jsonl` has every prompt's
  statistics, the raw model output and the score.
* **Speed-ups that do not change results:** each generation stops as soon as the first code line
  is complete, and on a GPU 8 prompts run together (4 at budget 4096). Decoding is greedy, so the
  predictions are the same as generating 64 tokens one prompt at a time.
* **Out of GPU memory:** the batch is split automatically. To force a smaller one, add
  `--batch-size 2` to the generation command.
* **Start a step over:** delete its folder under `results/` (or `data/`) in Drive and rerun the cell.
"""

# --------------------------------------------------------------------------- notebooks

META = {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
        "language_info": {"name": "python"}}


def notebook(intro, setup, sections, path):
    nb = nbf.v4.new_notebook()
    cells = [nbf.v4.new_markdown_cell(intro.strip("\n")), nbf.v4.new_markdown_cell("## Setup")]
    cells += [nbf.v4.new_code_cell(c.strip("\n")) for c in setup]
    for md, group in sections:
        cells.append(nbf.v4.new_markdown_cell(md.strip("\n")))
        cells += [nbf.v4.new_code_cell(c.strip("\n")) for c in group]
    cells.append(nbf.v4.new_markdown_cell(NOTES.strip("\n")))
    nb["cells"] = cells
    nb["metadata"] = META
    nbf.validate(nb)
    nbf.write(nb, path)
    print("wrote", path)


FINAL_INTRO = """
# CS621 final run: 1,400 tasks and the different-repository control

Run this in the **same Drive folder as the main run** (`Colab Notebooks/repo-rag-codegen`, with its
`data/main` and `results/main`). It reuses the main run's answers, adds the new control, and
builds the final report.

**Before you start**
1. **Runtime → Change runtime type → T4 GPU.**
2. Upload the new **`repo-rag-codegen.zip` (version 0.3.0)** to **My Drive → Colab Notebooks**,
   next to the old one. If Drive names it `repo-rag-codegen (1).zip`, that is fine: Setup unpacks
   the newest version over the code and never touches `data/` or `results/`.
3. Run the cells from top to bottom. The required part takes about 2 hours; the optional sweep
   about 1 hour more.

**If Colab disconnects:** reconnect, run the three **Setup** cells again, then rerun the cell
that stopped. Finished work is skipped.
"""

notebook(INTRO, (SETUP, INSTALL, CHECK, SETTINGS),
         ((PILOT_MD, PILOT), (MAIN_MD, MAIN), (FINAL_MD, FINAL), (FIXED_MD, FIXED), (REPORT_MD, REPORT)),
         HERE / "CS621_RepoBench_Colab.ipynb")
notebook(FINAL_INTRO, (SETUP, INSTALL, SETTINGS_FINAL),
         ((FINAL_MD, FINAL), (FIXED_MD, FIXED), (REPORT_MD, REPORT)),
         HERE / "CS621_Final_Run.ipynb")

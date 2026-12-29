# Running the graders on Kaggle

The graders need a GPU. Kaggle's free "GPU T4 ×2" gives about 30 GPU hours a week. **Don't run them on your Mac**: a model this size on the CPU is very slow and can freeze the machine.

| Model | Revision | Tag | Per item | Full run |
|---|---|---|---|---|
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | `qwen9b` | about 17 s | about 11 h |
| `google/gemma-4-E4B-it` | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | `gemma_e4b` | about 9.5 s | about 6 h |
| `Qwen/Qwen3-8B` (backup only) | `b968826d9c46dd6066d109eabc6255188de91218` | `qwen3_8b` | about 16 s | about 10 h |

**Always pass `--dtype float16`.** A T4 only emulates bf16, which is about 6× slower.

## 0. One-time setup

1. Create a Kaggle account and verify your phone number. Without verification you get no GPU and no internet access.
2. Upload the code as a **private** dataset named `grader-disagreement-code`:
   - **Datasets → New Dataset**.
   - Upload `grader-disagreement-code.zip`, which sits next to this repo. Rebuild it after each commit with the command at the end of this page.
3. Create a notebook:
   - **Code → New Notebook**.
   - In the right panel, set **Accelerator: GPU T4 ×2**, **Internet on**, and **Persistence: Files only**. With persistence, `/kaggle/working` survives a restart.
   - Click **Add Input** and choose the dataset.

**New code version:** upload the zip as a **New Version** of the dataset. A notebook keeps the version it was opened with, so in the Input panel use **⋮ → Check for updates**, or restart the session, then run the "update code" cell below. Check that you have the version you expect (step 1 prints the freeze stamp).

## 1. Setup cell (start of every session)

```python
import glob, os
SRC = glob.glob("/kaggle/input/**/grader-disagreement-code/grader-disagreement", recursive=True)[0]
if not os.path.exists("/kaggle/working/gd"):
    !cp -r {SRC} /kaggle/working/gd
%cd /kaggle/working/gd
!pip install -q -r requirements-grade.txt
!pip install -q --no-deps flash-linear-attention fla-core
!python scripts/00_get_data.py
!python -c "import torch, transformers, fla; print(torch.__version__, '|', transformers.__version__, '| fla ok')"
!cat FROZEN; echo
!nvidia-smi --query-gpu=memory.used --format=csv
```

- The pinned versions are torch 2.11 and transformers 5.23. `flash-linear-attention` makes Qwen3.5 fast. Install it with `--no-deps` so pip can't replace torch or transformers.
- `FROZEN` shows `prereg-v1…` once the plan is frozen. If it shows nothing, or `$Format…`, this copy predates the freeze, and real runs will refuse to start.
- Both GPUs should show 0 MiB used. If not, stop the session (power icon) and start again.

**Update code** (after a new dataset version; `results/` is untouched):

```python
!cp -r {SRC}/scripts {SRC}/src {SRC}/prompts {SRC}/docs {SRC}/FROZEN /kaggle/working/gd/
```

**After a kernel restart** the notebook forgets the folder and your variables. Rerun `%cd /kaggle/working/gd` and the `MODEL, REV, TAG = …` line.

## 2. Dev checks (done 2026-11-17, plan sec. 5)

These are kept for reference. Rerun them only if the model, prompts or code change.

```python
MODEL, REV, TAG = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "qwen9b"
# precision: fp16 vs bf16 reference
!python scripts/02_grade.py --model {MODEL} --revision {REV} --dataset asap_sas --dev 5 --probe-only --dtype float16 --out results/raw/prec_{TAG}_fp16.jsonl
!python scripts/02_grade.py --model {MODEL} --revision {REV} --dataset asap_sas --dev 5 --probe-only --dtype bfloat16 --out results/raw/prec_{TAG}_bf16gpu.jsonl
!python scripts/dev_compare_precision.py results/raw/prec_{TAG}_fp16.jsonl results/raw/prec_{TAG}_bf16gpu.jsonl
# parse rate and timing
!python scripts/02_grade.py --model {MODEL} --revision {REV} --dataset ellipse --dev 20 --dtype float16 --out results/raw/fp16_{TAG}_ellipse.jsonl
!python scripts/dev_report.py results/raw/fp16_{TAG}_ellipse.jsonl
```

- The bf16 reference runs on the GPU (emulated). A bf16 run on the CPU (`--cpu`) also works, but an 8B model in bf16 can use up the RAM and kill the kernel.
- `scripts/dev_profile.py MODEL REV DATASET` times each step of one item, to use if a run is unexpectedly slow.

## 3. Real runs (only after `git tag prereg-v1` and a zip rebuilt from that commit)

Run one model and one dataset per cell. A full run is longer than a session can last (about 12 h), so the script saves after every item and **picks up where it stopped** when rerun with the same `--out`.

```python
MODEL, REV, TAG = "google/gemma-4-E4B-it", "4ecc2ba63bcac23ba4a767fc87025b1450f84c9c", "gemma_e4b"
!python scripts/02_grade.py --model {MODEL} --revision {REV} --dtype float16 --dataset asap_sas --out results/raw/asap_sas__{TAG}.jsonl
!python scripts/02_grade.py --model {MODEL} --revision {REV} --dtype float16 --dataset ellipse --out results/raw/ellipse__{TAG}.jsonl
```

Then do the same for Qwen3.5-9B (`qwen9b`).

- **Switching models:** free the disk first, e.g. `!rm -rf ~/.cache/huggingface/hub/models--google--gemma-4-E4B-it`.
- **Each run** prints `stop tokens: [...]` near the start. For Qwen it must include `<|im_end|>`; for Gemma, `<turn|>`.

### Background runs (use these for long runs)

An interactive session depends on the browser staying connected. On 2026-12-05 the Gemma run lost its editor connection at about 1 h 50 m. The grading process kept running and finished, but the session became very hard to reattach to. A **background version** doesn't need a browser at all:

1. Make a **new notebook** with GPU T4 ×2 and Internet on, and add the `grader-disagreement-code` dataset as input. Use a new notebook because Save & Run All runs every cell.
2. Paste the single cell below, then use **Save Version → Save & Run All (Commit)**.
3. Change `DATASET` to `"ellipse"` and save another version. Kaggle runs it alongside the first one or queues it.
4. Follow progress in each version's **Logs**. When a version finishes, download its `*.jsonl` from the version's **Output** tab into `results/raw/`.

The grader is wrapped in `timeout 11h`, so even a slow run stops before Kaggle's 12 h limit and the output is still saved. To resume, add that version's output as an input to the notebook and save again: the cell copies the partial file back, and the script picks up where it stopped.

```python
# Qwen3.5-9B real run as a background version (Save Version -> Save & Run All).
# One dataset per version: save once with "asap_sas", then change it to "ellipse" and save again.
DATASET = "asap_sas"
MODEL, REV, TAG = "Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", "qwen9b"

import collections, glob, json, os, shutil, subprocess

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


def sh(cmd, check=True):
    print("$", cmd, flush=True)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    rc = p.wait()
    if check and rc != 0:
        raise SystemExit(f"failed ({rc}): {cmd}")
    return rc


SRC = sorted(glob.glob("/kaggle/input/**/grader-disagreement-code/grader-disagreement", recursive=True))[0]
WORK = "/tmp/gd"  # code and data stay out of the saved output
OUT = f"/kaggle/working/{DATASET}__{TAG}.jsonl"
if not os.path.exists(WORK):
    shutil.copytree(SRC, WORK)
os.chdir(WORK)
sh("cat FROZEN; echo")
sh("pip install -q -r requirements-grade.txt transformers==5.23.0")
sh("pip install -q --no-deps flash-linear-attention fla-core")
sh("python -c \"import torch, transformers, fla; print(torch.__version__, '|', transformers.__version__, '| fla ok')\"")
sh("python scripts/00_get_data.py")
sh("nvidia-smi --query-gpu=memory.used --format=csv")

# Resume from an earlier version's output, if that output was added as an input.
prev = glob.glob(f"/kaggle/input/**/{DATASET}__{TAG}.jsonl", recursive=True)
if prev and not os.path.exists(OUT):
    shutil.copy(prev[0], OUT)
    print("resuming from", prev[0])

# Stop cleanly at 11 h so Kaggle (12 h limit) still saves the output.
rc = sh(f"timeout 11h python -u scripts/02_grade.py --model {MODEL} --revision {REV} --dtype float16 "
        f"--dataset {DATASET} --out {OUT}", check=False)
print("grader exit code", rc, "(0 = done; 124 = stopped at 11 h, rerun with this output added as input)")

# Integrity check: every item should have 1 probe + 4 greedy + 5 sample rows.
per = collections.defaultdict(collections.Counter)
for line in open(OUT):
    r = json.loads(line)
    per[r["item_id"]][r["kind"]] += 1
want = sum(len(v) for v in json.load(open("results/sample_ids.json"))[DATASET].values())
shapes = collections.Counter(tuple(sorted(c.items())) for c in per.values())
print(f"{DATASET}: {len(per)}/{want} items; row shapes {dict(shapes)}")
```

In the log, check for `prereg-v1`, `5.23.0 | fla ok`, `stop tokens: [...]` including `<|im_end|>`, and at the end `976/976` (ASAP-SAS) or `1200/1200` (ELLIPSE) with a single row shape of 1 probe, 4 greedy and 5 sample rows.

## 4. Save the outputs

Persistence keeps `/kaggle/working`, but still download a copy after each run:

```python
!cd /kaggle/working/gd && zip -r /kaggle/working/raw_results.zip results/raw
```

Download `raw_results.zip` from the output panel on the right, then unzip it into `results/raw/` in your local repo.

## Rebuilding the upload zip (on your Mac, after each commit)

```bash
cd ~/Desktop/me/grader-disagreement && git archive --format=zip --prefix=grader-disagreement/ -o ../grader-disagreement-code.zip HEAD
```

`git archive` also fills in `FROZEN` with the freeze stamp (see `src/gd/prereg.py`).

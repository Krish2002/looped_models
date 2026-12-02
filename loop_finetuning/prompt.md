# Task: port the looped-Qwen2.5-3B fine-tuning project to the Dalia cluster (GB200 / B200)

You are working on a copy of a research project. It was built and fully tested on another cluster ("Kairos":
4×GH200 nodes, aarch64, no internet on compute nodes). Your job is to make it run on **Dalia**, an NVIDIA GB200 NVL72
system run by IDRIS/GENCI, whose compute nodes **do have internet**.

**What the user told us about Dalia. Expected, NOT yet verified. Measure it yourself in section 1. Where your
measurements differ, they win, and you adapt as described there:** each compute node (tray) has **4 NVIDIA B200 GPUs and
2 NVIDIA Grace CPUs**. Grace is **ARM, so the compute nodes are aarch64**, the same as Kairos's GH200 nodes.
B200 is Blackwell (compute capability 10.0, `sm_100`), with roughly 180–190 GB HBM3e per GPU (Kairos: ~96 GB usable).
The login node may be x86_64 or aarch64. Check it. Port it; do not redesign it. The model code, data pipeline and
training logic are verified (parity tests, FSDP gradient tests, resume tests) and must stay functionally identical.

## 0. Read first
- `README.md`: architecture, layout, commands.
- `REPORT.md`: what was verified, hyperparameters, known limitations.
- `slurm/env.sh` and `slurm/*.sbatch`: every cluster-specific detail lives here, plus a few hardcoded paths (listed in section 3).

## 1. Verify the architecture BEFORE installing anything, then adapt to what you find
Do not install anything, pick wheels or edit Slurm scripts until this section is done.
Login and compute nodes can have different CPU architectures. On Kairos the login node was x86_64 and the GPU nodes
were aarch64, so an env built on the login node did not work. Dalia's compute nodes should be aarch64 (Grace). Check both
kinds of node yourself, and also check whether a GPU job sees all 4 GPUs of one tray. IDRIS clusters often require
`--gres=gpu:N`, a `-A <project>@<partition>`-style account, `--hint=nomultithread` and `module` loads. Look at the
IDRIS/Dalia documentation and the site's example job scripts:

```bash
# login node
uname -m; cat /etc/os-release | head -3; ldd --version | head -1; lscpu | head -20
sinfo -s; sinfo -o "%P %G %l %D %c %m"          # partitions, GPUs/node, time limits, CPUs, memory
sacctmgr -n show assoc user=$USER format=account,partition,grpjobs,maxwall,grptres
module avail 2>&1 | head -50                      # is there a module system / CUDA / Python module?
df -h $HOME; echo $SCRATCH $WORK                  # find the right filesystem for a ~200 GB project (quotas!)

# a GPU compute node (short interactive job; adapt partition/account)
srun -p <gpu-partition> -A <account> -N 1 --gres=gpu:4 --exclusive -t 00:15:00 bash -c '
  uname -m; lscpu | grep -E "Model name|Vendor|Architecture|^CPU\(s\)|NUMA"; ldd --version | head -1; free -g
  nvidia-smi -L                                    # expect 4 x B200
  nvidia-smi; nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv
  nvidia-smi topo -m
  curl -sI https://huggingface.co | head -1'
```
Write down: CPU architecture of the login and compute nodes, glibc version, NVIDIA driver version and the highest CUDA
it supports, GPUs per node, GPU memory, CPUs/RAM per node, partitions, account, wall-time and job limits.
**Pick the wheel platform (x86_64 vs aarch64) and the CUDA build of torch from the compute node's results, not the login node's.**
If the login node has a different architecture, build the env inside a compute-node job (compute nodes have internet).
Put a short "Dalia cluster facts" section at the top of `REPORT.md` with these results, written as *expected vs. measured*.

**Then decide from the measurements, not from the expectations above:**

| what you measured | what to do |
|---|---|
| compute node `uname -m` = `aarch64` (expected) | aarch64 wheels (manylinux aarch64 / nvidia `*_sbsa`). The Kairos versions apply directly |
| compute node = `x86_64` | x86_64 wheels instead. The pinned versions stay the same; only the platform changes |
| login node arch ≠ compute node arch | build the env **inside a compute-node job** (it has internet), or cross-install with `uv pip install --python-platform <arch>-manylinux_2_<glibc minor>` matching the **compute** node's glibc. Never use an env built for the login node on the GPUs |
| login node arch = compute node arch | building on the login node is fine, but run the env check (section 2) on a GPU node |
| GPU = B200 / `compute_cap` 10.0 (expected) | torch must list `sm_100` in `torch.cuda.get_arch_list()` |
| a different GPU (e.g. GB300 / compute_cap ≠ 10.0, H100) | pick a torch build whose arch list includes that compute capability. Re-check memory before reusing the Kairos batch sizes |
| driver's max CUDA (`nvidia-smi` header) ≥ 13.2 | torch 2.14.0+cu132 as on Kairos |
| driver's max CUDA < 13.2 | the newest torch 2.14.x CUDA build the driver supports (e.g. cu130 / cu128). Do not upgrade the driver or use a CUDA compat hack without asking |
| **4 GPUs per node (expected)** | keep the Kairos layout exactly (section 3.5) |
| a different GPU count per node (e.g. 2 or 8) | **stop and ask the user** before changing `world × grad_accum` (it changes the training plan). Propose options with tokens/step ≈ 392k |
| GPU memory < ~90 GB | the Kairos `micro_tokens = 32,768` may not fit. Run the `profile` step and report before changing anything |
| no internet on compute nodes after all | stage downloads (wheels, Qwen snapshot, OpenThoughts) on a node that has internet into the project dir, then install or load offline (the Kairos method, see `REPORT.md`) |
| `module` system offers CUDA / Python / NCCL modules | prefer the project-local uv env with pip CUDA wheels. Load site modules only if the site docs require them for GPU jobs, and record which ones |

If something doesn't fit any row, describe it to the user and propose a fix before going on.

## 2. Build the Python env (inside the project: `env/dalia/`)
Use `uv` (install it into the project if it is missing) and Python 3.12. The Kairos training env had these versions:

| package | Kairos version | rule |
|---|---|---|
| torch | 2.14.0+cu132 (aarch64 wheel; worked on GH200) | keep **2.14.0 aarch64** (manylinux aarch64 / "sbsa" CUDA wheels). The CUDA build must include sm_100 and be supported by the Dalia driver; if the driver is too old for cu132, use the newest cu12x/cu13x build of 2.14 it supports |
| transformers | **5.24.1** | **exact pin.** `src/looped_qwen` uses transformers internals (`masking_utils.create_causal_mask`, `cache_utils.DynamicLayer`, `transformers.initialization`, `ALL_ATTENTION_FUNCTIONS`, `slice_logits_to_keep`) |
| huggingface-hub | 2.5.0 | pin (`huggingface_hub.dataclasses.strict` is used) |
| tokenizers / safetensors | 0.23.3 / 0.8.0 | pin |
| numpy / tqdm / pandas / pyarrow | 2.3.5 / any / any / any | |
| math-verify | 0.8.0 | eval only (replaces the Kairos `env/eval-overlay`) |

Install with the compute node's architecture: either build the env inside a compute-node job, or, if the login node is
x86_64, pass `uv pip install --python-platform aarch64-manylinux_2_XX`, where XX matches the compute node's glibc
(Kairos used `aarch64-manylinux_2_34`). On aarch64, `uv pip check` reports the nvidia `*_sbsa` wheels as the wrong
platform. That is a known false positive. Do not use conda or pip wheels built for x86.
vLLM, flash-attn and other Kairos packages are **not** needed. Training uses torch's own `torch.nn.attention.varlen.varlen_attn`.
Save the exact resolved package list to `env/dalia.lock.txt` (`uv pip freeze`).

Check the env on a GPU node before doing anything else:
```python
import torch, transformers
print(torch.__version__, torch.version.cuda, transformers.__version__, torch.cuda.get_device_name(0), torch.cuda.get_arch_list())
assert "sm_100" in torch.cuda.get_arch_list() or "sm_100a" in str(torch.cuda.get_arch_list())
from torch.nn.attention.varlen import varlen_attn   # must import, and must run on a bf16 GPU tensor
```
Also run a short varlen_attn forward and backward on the GPU. If it fails on Blackwell with this torch version, report the
error and try the closest torch version that works. Do not replace the attention implementation in the model.

## 3. Code changes (keep them minimal; list every one in REPORT.md)
1. **Base model from the Hugging Face Hub, cached inside the project.** Create `<project>/.hf_home/` and set
   `HF_HOME=<project>/.hf_home` in `slurm/env.sh`. All downloads (model, dynamic-module cache) go there.
   `scripts/convert.py` reads the source `*.safetensors` files and `config.json` **from a local directory**
   (for the bit-exact check), so do **not** just pass a repo id. In `scripts/common.py`, replace the hardcoded
   `QWEN_SRC` path with a function or value that resolves a local snapshot:
   ```python
   from huggingface_hub import snapshot_download
   QWEN_SRC = os.environ.get("QWEN_SRC") or snapshot_download("Qwen/Qwen2.5-3B-Instruct", revision=QWEN_REVISION)
   ```
   Pin `QWEN_REVISION` to a commit hash (look up the current one once and record it in REPORT.md). Make sure it does
   not download 4 times in parallel under torchrun: download once in the sbatch script before `torchrun`, or only on rank 0
   followed by a barrier. The same applies to `scripts/prepare_data.py --tokenizer` (default `/gpfs/...`).
2. **Online/offline flags.** Remove `HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE / HF_DATASETS_OFFLINE` from `slurm/env.sh`.
   **Exception:** the offline subprocess in `scripts/verify_conversion.py` (around line 422) is a deliberate test that an
   exported checkpoint loads standalone via `trust_remote_code`. Leave that test as it is.
3. **Paths.** Replace every `/gpfs/work/p26037/...` path with one derived from the project root (e.g. `$(dirname "$0")`
   or a `ROOT` variable in `env.sh`): `slurm/env.sh`, every `#SBATCH -o`, `SCRIPT=` in `train_main.sbatch`,
   `scripts/prepare_data.py --project_root/--tokenizer`, `scripts/eval_math.py` (eval-overlay path → just import
   `math_verify` from the env). `grep -rn /gpfs .` must come back empty, apart from historical logs and REPORT.md text.
4. **Slurm headers.** Replace the partition, account, `--gres`, `--exclusive`, `-t`, CPU and memory values with Dalia's. The
   `prepare_data` / `verify_cpu` jobs used an x86 CPU env (`env/login-x86`). On Dalia, use `env/dalia` (aarch64) for everything:
   run data prep and CPU checks on a compute node, or on a Grace CPU partition if one exists, not on an x86 login node. Keep the auto-resubmit and clean-stop logic in `train_main.sbatch` (it computes the time left
   from `squeue`; check that this still works on Dalia).
5. **GPU layout: keep Kairos's exactly** (provided section 1 confirmed 4 GPUs per node; otherwise ask the user). With 4 GPUs, like Kairos, keep
   **4 GPUs × grad_accum 3 × 32,768-token micro-batches ≈ 392k tokens per optimizer step, 1,490 steps**. Then the
   deterministic packing plan (`build_plan` in `common.py`, which depends on `world × grad_accum` and `micro_tokens`) and
   every hyperparameter are identical to Kairos, and `torchrun --nproc_per_node 4` stays as it is. Do **not** raise
   `micro_tokens` just because B200 has twice the memory: that changes the plan and breaks comparability. If memory
   headroom tempts you, report the `profile` numbers to the user and let them decide. The main run and the unlooped
   control must always use the identical setting. Do not change LR, schedule, data or `max_seq_len` (24,576).
   Training is single-node FSDP2 (`torchrun --standalone`, 1 tray = 4 GPUs). Do not make it multi-node, even though NVL72
   connects 72 GPUs over NVLink.

## 4. Data and checkpoints
The project arrives as a git repo: `git clone https://github.com/Krish2002/looped_models.git && cd looped_models/loop_finetuning`.
The repo root mirrors the Kairos layout. Only `loop_finetuning/` is tracked, and it is the **project root** for everything in this prompt. `.gitignore` excludes runs, checkpoints, envs, logs, the raw
dataset and **`data/processed/openthoughts_math_v1/train_tokens.npy` (2.4 GB, over GitHub's limit)**. Everything else
in `data/processed/openthoughts_math_v1/` is in git: index, ids, val tokens, audits, stats and benchmark question files.
The benchmark sources (`data/benchmarks/`) and the AIME 2024/2025 parquets (`data/aime24|aime25/`; on
Kairos they were at `<root>/data/...`, so use `prepare_data.py --project_root .`) are in git too.

**Rebuild `train_tokens.npy` and check it against the Kairos hashes.** Do this after section 2 (env) and section 3.1
(Qwen snapshot cached in `.hf_home`). It is CPU-only: about 2–3 min on 48 cores, ~20 GB RAM peak (Kairos used `-c 48 --mem=200G`).
Run it in a CPU (or GPU) job, from the project root, with the env active and `HF_HOME=$PWD/.hf_home`:

```bash
# 1. tokenizer must be byte-identical to the one used on Kairos
QWEN=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-3B-Instruct', revision='<QWEN_REVISION>'))")
(cd "$QWEN" && sha256sum -c "$OLDPWD/TOKENIZER_SHA256.txt")          # all 4 must say OK

# 2. raw dataset, pinned revision (only the metadata shards are read)
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("open-thoughts/OpenThoughts-114k", repo_type="dataset",
                  revision="bd093c3994fd54d2390985b66988ddf282a55eb6",
                  allow_patterns=["metadata/*", "README.md"], local_dir="data/raw/OpenThoughts-114k")
PY

# 3. rebuild into a SCRATCH dir (never over the git copy)
export TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=${SLURM_CPUS_PER_TASK:-16}
python scripts/prepare_data.py --raw data/raw/OpenThoughts-114k --bench_root data/benchmarks \
    --project_root . --tokenizer "$QWEN" --out data/rebuild_check

# 4. verify, then install the one missing file
python - <<'PY'
import json
a = json.load(open("data/processed/openthoughts_math_v1/dataset_stats.json"))["files"]
b = json.load(open("data/rebuild_check/dataset_stats.json"))["files"]
assert a == b, "raw OpenThoughts shards differ from Kairos"; print("raw shards OK")
PY
(cd data/rebuild_check && sha256sum -c ../../DATA_SHA256.txt)        # all 6 must say OK
cp data/rebuild_check/train_tokens.npy data/processed/openthoughts_math_v1/
python -c "import json; L=lambda p:{k:v for k,v in json.load(open(p)).items() if k!='elapsed_s'}; assert L('data/rebuild_check/dataset_stats.json')==L('data/processed/openthoughts_math_v1/dataset_stats.json'); print('stats identical')"
rm -rf data/rebuild_check
```
`--project_root .` works because the script reads `{project_root}/data/aime24/aime24.parquet`. Check this against
`prepare_data.py` lines ~75–85. If the paths don't line up, pass the right root or fix the default; don't move files around.
The defaults for `--project_root` and `--tokenizer` still point at Kairos `/gpfs/...` paths, so replace them too (section 3.3).

**If any hash differs, find out why and try to fix it first:**
1. Tokenizer check failed → wrong Qwen revision. Pin the revision whose tokenizer files match `TOKENIZER_SHA256.txt`
   (look through the repo's commit history on the Hub).
2. Raw-shard check failed → wrong OpenThoughts revision or incomplete download. Re-download at the pinned revision.
3. Both checks pass but the outputs differ → most likely a different `tokenizers` version (Kairos: 0.23.3; pin it exactly)
   or `pandas`/`numpy` behaviour. Pin to the Kairos versions and rebuild.

**If it still differs after that, use the Dalia rebuild as the dataset.** This is acceptable as long as **all** Dalia runs
(main and control) use it. It only breaks exact comparability with runs trained on Kairos. Rules:
- **Never mix files.** `train_tokens.npy` is only valid together with the `train_index.npy`, `train_ids.json` etc. built in the
  same run (the index stores offsets into the tokens). Replace the **entire** `data/processed/openthoughts_math_v1/` with the
  rebuilt directory (all files, including `val_*`, `benchmarks/`, audits, `dataset_stats.json`). Keep the same path, so no
  config or script change is needed.
- Before adopting it, compare the rebuilt `dataset_stats.json` with the Kairos one (git history) and report the differences: row
  counts per stage, removed duplicates/contamination, train/val split counts, token-length percentiles, context retention at
  24,576. The example counts should be identical (filtering doesn't depend on the tokenizer, except for length exclusion);
  token totals may differ slightly. A large difference (e.g. a different number of examples or a different val set) means
  something is wrong, so stop and tell the user.
- Write `DATA_SHA256_dalia.txt` for the new files. Record in REPORT.md that the Dalia dataset differs from Kairos, why, and the
  stats diff, and commit the changed small files on the `dalia` branch.
- Tell the user, in one line, that the dataset was rebuilt and is not byte-identical to Kairos.

(Alternative, only if the user prefers exact Kairos data: they copy the Kairos `train_tokens.npy` over manually and you check it
with `sha256sum -c DATA_SHA256.txt`.)
- `checkpoints/looped_qwen2.5-3b_init` is **not** in the bundle. Rebuild it with `python scripts/convert.py` (it downloads Qwen
  via step 3.1 and checks every pretrained tensor is bit-exact). The new loop params are drawn on CPU with seed 1234, so the
  result should match Kairos. Record its sha256 in REPORT.md.
- `runs/`, `logs/`, `env/` from Kairos are not copied. Every run starts fresh on Dalia.
- Commit the code changes on a `dalia` branch. Never commit large files (env, HF cache, runs, checkpoints, tokens);
  keep `.gitignore` covering them.

## 5. Validate in this order (stop and report if a step fails)
1. env check (section 2) on a GPU node;
2. `python scripts/convert.py`;
3. `sbatch slurm/preflight.sbatch` with all steps: `verify` (parity vs. original Qwen), `fsdp` (FSDP2 gradients vs.
   unsharded), `smoke` (train + resume ≡ uninterrupted), `eval`, `profile`. Compare against the Kairos numbers in
   REPORT.md section 2. Expect small bf16 differences between GPU types. Anything structural (a parity failure, a resume mismatch
   beyond bf16 noise, NaNs) is a blocker;
4. only then: `sbatch slurm/train_main.sbatch` (main, 3 passes) and, if asked, `CFG=configs/control_unlooped.json sbatch slurm/train_main.sbatch`.

## 6. Ground rules
- Don't change the model's math, the data or the hyperparameters to make something work. Report the problem instead.
- Ask the user before submitting long training jobs and before choosing the GPU layout (section 3.5).
- Keep everything inside the project directory (env, HF cache, runs, logs). Check filesystem quotas first: a run
  writes ~170 GB of DCP checkpoints (`keep_last: 2`).
- At the end, update README.md (commands for Dalia) and REPORT.md (cluster facts, env versions, every code change, Qwen revision,
  preflight results vs. Kairos, chosen GPU layout and its tokens/step).

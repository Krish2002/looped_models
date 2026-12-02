# Looped Qwen2.5-3B (Inkling-2-Mini-style 3-pass retrofit) — full SFT on OpenThoughts math

Everything for this experiment lives in this directory. The source checkpoint
`../models/Qwen2.5-3B-Instruct` is only read.

## Architecture (src/looped_qwen)

```
h = layers[0:9](embed(ids))                      prelude, once
for pass p in 1..3:                              loop_num_passes (default 3)
    x = h                                        every pass restarts from the SAME prelude output
    x = layers[9:18](x)  -> write a_p            block A (shared params; write = sum of attn+MLP updates, FP32)
    x = layers[18:27](x) -> write b_p            block B (shared params)
    passes >= 2: every middle layer reads rms(a_{p-1}), rms(b_{p-1}) at its Q, K, V and MLP inputs
logits = lm_head(norm(layers[27:36](x_3)))       final block once, on the last pass only; lm_head tied to embed
```
Read site: `w = softmax([u·A, u·B]/sqrt(H))` per token; `m = w0 A + w1 B`;
`z = P[rms(x); rms(m)]` (rank 64); `x_mix = (1 - tanh(F z)) x + tanh(G z) m` (FP32).
Q/K/V: `input_layernorm(x_mix_{q,k,v})` → own pretrained projection; MLP: `post_attention_layernorm(x_mix_mlp)`;
sublayer outputs are added to the ORIGINAL residual. P random (std 0.02), F = G = 0, u = 0 at init, so the
initialised model is exactly Qwen (verified). 72 layer applications, 36 distinct layers, 72 KV caches.

Consequence of "every pass restarts from the prelude output": with identity gates, passes 2-3 recompute pass 1
exactly, so **identity gates ≡ 1 pass**. The loop can only help through the gated cross-pass messages;
training logs `loop_benefit_nats(identity-normal)` and gate openness (`gates/*`) at every evaluation.

## Layout
```
src/looped_qwen/            configuration + modeling (also copied into every exported checkpoint)
scripts/prepare_data.py     OpenThoughts math -> filtered, deduped, contamination-screened, tokenised, split
scripts/convert.py          Qwen2.5-3B -> initialised looped checkpoint (pretrained tensors verified bit-exact)
scripts/verify_conversion.py  parity / structure / optimizer / open-gate KV cache / fresh-process reload checks
scripts/test_fsdp_grads.py  FSDP2 gradients vs unsharded reference (shared layers, tied embedding, loop params)
scripts/train.py            FSDP2 full SFT, packed varlen attention, deterministic resumable step plan
scripts/export_checkpoint.py  any DCP training checkpoint -> standalone HF checkpoint
scripts/eval_math.py        AIME24/25/26, MATH-500, GSM8K, held-out val with the looped model (HF generate)
configs/main_looped.json    main run (3 passes, 1 epoch)       configs/control_unlooped.json  unlooped control (1 pass)
slurm/*.sbatch              data prep (CPU), preflight checks + profiling, main training (auto-resubmit)
data/processed/openthoughts_math_v1/   tokens, splits, stats, audits, benchmark question files
checkpoints/looped_qwen2.5-3b_init      converted, untrained starting point
runs/<run>/                 metrics.jsonl, checkpoints/step_N (DCP, resumable), export/epochK_stepN, export/best
```

## Commands
```bash
cd /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning
sbatch slurm/prepare_data.sbatch                       # CPU node, offline
env/login-x86/bin/python scripts/convert.py            # or any node
sbatch slurm/preflight.sbatch                          # all checks + profiling on one 4-GPU node
sbatch slurm/train_main.sbatch                         # main run; resumes + resubmits itself until DONE
CFG=configs/control_unlooped.json sbatch slurm/train_main.sbatch   # control (NOT launched yet)
```

## Offline loading
```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
d = "runs/main_looped_3pass_1ep/export/best"
tok = AutoTokenizer.from_pretrained(d, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(d, trust_remote_code=True, dtype=torch.bfloat16).cuda().eval()
model.config.loop_num_passes = 3              # evaluation switch 1 (default 3)
model.config.loop_force_identity_gates = False  # evaluation switch 2 (True: keep=1, gain=0 everywhere)
msgs = [{"role": "user", "content": "What is the sum of the first 100 positive integers?"}]
ids = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True).to("cuda")
out = model.generate(**ids, max_new_tokens=4096, do_sample=True, temperature=0.6, top_p=0.95)
print(tok.decode(out[0, ids["input_ids"].shape[1]:]))
```
Both switches can also be passed per call: `model(..., loop_num_passes=1)`, `model(..., loop_force_identity_gates=True)`.
Export env needs: torch >= 2.10 (varlen attention is only used for packed training), transformers 5.24.

## Benchmarks (later; one node, 4 GPUs)
```bash
CK=runs/main_looped_3pass_1ep/export/best
T="torchrun --standalone --nproc_per_node 4 scripts/eval_math.py --ckpt $CK"
sbatch slurm/node4.sbatch "$T --bench aime24 aime25 aime26 --n_samples 8"
sbatch slurm/node4.sbatch "$T --bench math500 gsm8k"
sbatch slurm/node4.sbatch "$T --bench aime24 aime25 aime26 --n_samples 8 --identity_gates --tag _nocomm"
sbatch slurm/node4.sbatch "$T --bench math500 gsm8k --identity_gates --tag _nocomm"
```
Prompt = raw problem as the single user turn (training format; `--prompt boxed` adds an instruction).
Sampling defaults: T=0.6, top-p 0.95, 24,576 new tokens. Answers: last `\boxed{}` after `</think>`
(fallback: last number for AIME/GSM8K); MATH-500 uses math-verify (staged in env/eval-overlay).
Checkpoint selection uses validation loss only (export/best); benchmarks never drive selection.

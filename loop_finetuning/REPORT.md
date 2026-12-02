# Looped Qwen2.5-3B — implementation, critiques, fixes, readiness

Experiment root: `/gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning`
Status (2026-12-01 11:30): everything below is **implemented and tested**; the 1-epoch main run is
**submitted** (job 124434, `gpu` partition, pending, Slurm estimate 2026-12-02 ~14:54). Nothing is trained yet.

---

## 1. What was implemented

### Environment and cluster
- **Cluster:** 4×GH200 (96 GB usable each) per node, aarch64 and offline. Login node is x86 with internet.
- **Partitions:** account p26037 cannot run on `full-gpu` (GrpJobs=0). `gpu` allows 2 running jobs with a 36 h limit. `shared-gpu` is capped at 2 GPUs.
- **Training env:** the existing `envs/inkling-vllm` env (torch 2.14 cu132, transformers 5.24.1), reused read-only. Nothing was installed into it.
- **Eval-only dependency:** `math-verify` (pure Python), staged on the login node into `env/eval-overlay`.
- **x86 tooling env** `env/login-x86` (CPU torch, same transformers version): used for data prep on CPU nodes and for CPU unit tests.

### Model (`src/looped_qwen/`)
```
h = layers[0:9](embed(ids))                     prelude, once
for pass p = 1..3:  x = h                       EVERY pass restarts from the same prelude output
    x = layers[9:18](x)  -> write a_p           block A (shared Parameter objects)
    x = layers[18:27](x) -> write b_p           block B (shared)
    pass >= 2 reads rms(a_{p-1}), rms(b_{p-1}) at Q, K, V and MLP of every middle layer
logits = lm_head(norm(layers[27:36](x_3)))      final block once; lm_head tied to embed_tokens
```
- **Block write:** the sum of the attention and MLP updates of the block's layers, accumulated in FP32 and kept attached to autograd.
- **Read site:** 4 per middle layer (Q, K, V, MLP), each with its own reader `u` and its own rank-64 gate (P, F, G). Readers and gates are reused on passes 2 and 3. The math:
  - `w = softmax([u·A, u·B]/√H)`, computed per token over the two blocks
  - `m = w0·A + w1·B`
  - `z = P[rms(x); rms(m)]`
  - `x_mix = (1 − tanh(Fz))·x + tanh(Gz)·m`
  - All of this is computed in FP32.
- **Where the mixed inputs go:**
  - Q/K/V: `input_layernorm(x_mix_{q,k,v})`, then each goes through its own pretrained projection.
  - MLP: `post_attention_layernorm(x_mix_mlp)`, then the MLP.
  - Sublayer outputs are added to the ORIGINAL residual.
- **Init:** P ~ N(0, 0.02); F = G = 0; u = 0.
- **Size:** 37,896,192 new FP32 parameters; 3,123,834,880 total, all trainable.
- **Attention:**
  - Packed training uses torch `varlen_attn` (flash, document-isolated, per-document positions).
  - Inference uses HF SDPA plus a DynamicCache with **one KV cache per (layer, pass) = 72**.
- **Evaluation switches:**
  - `loop_num_passes` (default 3).
  - `loop_force_identity_gates` (keep = 1, gain = 0).
  - Both can be set in the config or passed per call.
- **Export:** standalone HF checkpoint with custom code (`trust_remote_code`), tokenizer and generation config. BF16 backbone, FP32 loop parameters.

### Data (`scripts/prepare_data.py`)
OpenThoughts-114k, config `metadata`, split `train`, pinned at revision `bd093c3994fd54d2390985b66988ddf282a55eb6`.

| stage | rows |
|---|---|
| total / math domain (all `numina_math`) | 113,957 / 89,120 |
| malformed removed (empty solution) | 3 |
| duplicates removed (normalized problem; signs/numbers/exponents kept) | 200 |
| benchmark overlap removed (MATH-500: 73, AIME-2026: 1; 1 exact, rest near) | 74 |
| eligible → train / val (seed 42, 98/2 by problem) | 88,843 → 87,066 / 1,777 |
| within 24,576 tokens → used | train 86,760 (306 excluded) / val 1,772 (5 excluded) |

- **Benchmarks screened:** MATH-500, GSM8K test, AIME 2024 (local), AIME 2025 (MathArena + local), AIME 2026 (MathArena). Audits are in `data/processed/openthoughts_math_v1/audit_*.jsonl`.
- **Format (Qwen chat template, default system prompt):** user = problem; assistant = `<think>\n{reasoning}\n</think>\n\n{solution}<|im_end|>`.
- **Loss mask:** the assistant content and `<|im_end|>` are supervised. System, user, the assistant header and padding are set to −100. See `example_decoded.txt`.
- **Context budget (complete examples only, no truncation):**

  | max length | examples kept | tokens kept |
  |---|---|---|
  | 8,192 | 69.8% | 43% |
  | 16,384 | 94.2% | — |
  | **24,576 (chosen)** | **99.65%** | — |

### Training (`scripts/train.py`, FSDP2 on 1 node / 4 GPUs)
- **Precision:** BF16 compute with FP32 master weights.
- **Loop parameters:** kept outside sharding as replicated FP32 tensors, with an explicit gradient all-reduce.
- **Memory:** gradient checkpointing per layer application; chunked cross-entropy so the [T, vocab] logits are never materialized.
- **Batching:** token-packed micro-batches of 32k tokens, built by a deterministic first-fit-decreasing plan. Every example is used exactly once per epoch, and every rank runs the same number of micro-batches.
- **Loss normalization:** sum of CE / total supervised tokens across the whole step (all micro-batches and all ranks).
- **Checkpoints:** resumable DCP checkpoints (model + optimizer + scheduler + plan hash) every 100 steps. The job stops cleanly before the wall limit and resubmits itself.
- **Validation every 100 steps:** val loss, val loss with identity gates (= the loop benefit) and gate statistics. The final checkpoint is chosen by val loss only.

**Main config (1 epoch):**

| hyperparameter | value |
|---|---|
| passes | 3 |
| max length / micro-batch | 24,576 / 32,768 tokens |
| world × grad_accum | 4 × 3 |
| optimizer steps | **1,490** (warmup 45) |
| tokens per step | ~392k (~58 examples) |
| total tokens | **584.6M** (574.4M supervised) |
| backbone LR | 2e-5 |
| loop-parameter LR | 2e-4 (10×, weight decay 0) |
| schedule | cosine down to 10% |
| AdamW β / weight decay | (0.9, 0.95) / 0.01 |
| clip / seed | 1.0 / 42 |

The control (`configs/control_unlooped.json`) is identical except for 1 pass, so it uses the same examples in the same order and the same token budget. It has not been launched.

---

## 2. Verification results (real checkpoint, GPU unless noted)

| check | result |
|---|---|
| pretrained tensors after conversion | 434/434 bit-exact vs source |
| Qwen vs looped at 1 pass (logits, h entering layer 28) | **0.0 / 0.0** max abs, next-token agreement 100% |
| Qwen vs looped at 3 passes, init gates | **0.0 / 0.0** |
| noise floors for reference (BF16) | SDPA vs eager 2.75; BF16 vs FP32 6.6 (max logit abs) |
| packed varlen (train path) vs SDPA (inference path) | max 6.07, mean 0.043, 98.8% agreement (≈ backend noise) |
| structure | 72 layer applications, 36 distinct; middle layers called 3×; tied embedding; optimizer holds all 3,123,834,880 params once |
| optimizer steps on real batch | finite loss (1.07→0.26 in 8 steps); backbone updated; F/G grads > 0 at init; reader/P grads exactly 0 at step 1, > 0 from step 2 |
| KV cache, OPEN gates, 8 decode steps, 72 caches | **FP64 2.3e-13**, FP32 1e-4, BF16 0.72 (closed-gate BF16 floor 0.5), argmax 100% |
| aliased-cache mutation (bug on purpose) | detected |
| `generate()` with vs without cache | identical tokens (FP32) |
| fresh offline process, `trust_remote_code` | logits **0.0** diff; tokenizer/eos OK; loop config OK; tied; FP32 loop params; `generate()` works |
| switches | identity gates == 1 pass **exactly**; config switch == kwarg |
| FSDP2 (4 GPUs) vs unsharded reference, FP32 | rel. grad error ≤ 2e-6 for every group (embedding, prelude, shared middle, loop, final) |
| BF16 vs FP32 gradient direction | cosine ≥ 0.993 (closed and realistic open gates); grad norm within 0.2% |
| stop-at-step-3 + resume vs uninterrupted | CPU: bitwise identical; GPU: within kernel nondeterminism (≤ 8e-4 loss) |
| smoke eval through the real looped model | ran with 3 passes / identity / 1 pass |
| throughput (24,576 / 32k micro-batches) | **12.3k tokens/s per node, 37.7 GB peak per GPU** |

Reports: `runs/verify/verify_report*.json`, `runs/verify/fsdp_grad_test_*.json`, `runs/profile/*`,
`runs/smoke_b/resume_vs_uninterrupted.json`, logs in `logs/`.

---

## 3. Critiques found and how each was fixed

1. **Bug: loop gradients were summed across the wrong parameters on multiple GPUs.** The replicated loop parameters were all-reduced as one flattened buffer ordered by `id(p)` (memory address), which differs between ranks. Each rank added *other* parameters' gradients together (relative error up to 1e4) while the backbone looked perfect.
   - *How it was caught:* the CPU FSDP-vs-reference gradient test.
   - *Fix:* order by parameter name, plus a startup assertion that names and shapes are identical across ranks.
   - *Now:* relative error ≤ 2e-6.
2. **Bug: final training step could crash.** The plan builder raised an error when the last step of an epoch could not be split evenly across 4 ranks.
   - *Fix:* pad with *dummy* micro-batches (zero supervised tokens but a connected graph), so every rank runs the same collectives with zero gradient.
   - *Tests:* gradient equality with a dummy on one rank; exhaustive plan tests (every example exactly once, equal micro-batches per rank, bins ≤ cap).
3. **The 8k context budget was biased.** It drops 30% of problems and 57% of tokens, mostly the hardest (longest) ones.
   - *Fix:* measured lengths after chat formatting and profiled memory and throughput, then chose 24,576 (99.65% kept, 37.7 GB per GPU).
4. **The original hyperparameters were weak for teaching the loop.**
   - *Finding:* each pass restarts from the prelude output, so with closed gates passes 2–3 merely recompute pass 1 (**identity ≡ 1 pass**, verified exactly). The loop can help *only* through the gates, which start closed.
   - *Fixes:* a separate 10× LR (2e-4) and no weight decay for the loop parameters; more optimizer steps per token (grad_accum 3 → 1,490 steps); logging of the actual loop benefit (val loss with identity gates − val loss normal) and gate openness.
5. **Concern: messages might be negligible next to the residual stream.** Messages are unit-RMS, mixed into the raw residual.
   - *Measured:* Qwen's middle-layer residual RMS is ~1.0–1.9 for normal tokens, the same scale. Only the attention-sink first token is ~85, which the gate therefore naturally protects.
   - *Outcome:* the specified equations are kept unchanged.
6. **Test design: a randomly perturbed model was chaotic, hiding real bugs behind noise.** Large random keep-gate weights distort Qwen's massive-activation channels, amplifying FP32 rounding ~10⁴×. That produced false "failures" and a misleading 0.7 BF16 gradient cosine.
   - *Fix:* well-conditioned open gates for tests; **FP64** as the exactness criterion; BF16 compared against measured closed-gate noise floors.
7. **Precision leaks in the exactness tests.**
   - The gate math hard-coded `.float()`; it now computes in promote(dtype, FP32). This is unchanged for BF16/FP32 and true FP64 when testing.
   - The final norm went through HF's FP32-casting RMSNorm (GPU reduction order varies with sequence length). It now uses the same helper, bit-identical for BF16/FP32.
   - Comparisons were done in FP32. They are now done in FP64.
8. **FP32 would have crashed packed training.** Flash varlen attention only supports fp16/bf16, so FP32 now falls back to an exact per-document SDPA path.
9. **Export / loading problems.**
   - The tokenizer prompted for remote code; `trust_remote_code=True` is now used everywhere.
   - The fresh-process test ran from `/tmp` with a relative path; it now uses absolute paths.
   - The BF16 cache test had cast the FP32 gates to BF16; it now casts the backbone only, as at real inference.
10. **Scheduler.** `full-gpu` is unusable for this account (GrpJobs = 0), so the run uses `gpu` (36 h limit). The job stops cleanly before the limit, saves, resubmits itself and resumes without repeating examples.
11. **Eval scoring.**
    - `\$18`-style and `\text{18 dollars}` answers weren't parsed for GSM8K; fixed.
    - MATH-500 uses math-verify symbolic equivalence.
    - Answers are taken from the last `\boxed{}` after `</think>`.

---

## 4. Why this state is ready for the full run
- **Correct starting point:** the model is exactly Qwen at init (0.0 difference), so any change during training comes from learning.
- **Gradients verified end to end on the real model and real data:** shared layers, tied embedding, loop parameters, distributed normalization, clipping, and BF16 direction.
- **Inference verified with open gates:** the per-pass KV cache is exact in FP64, the mutation test proves the check would catch aliasing, and `generate()` and the offline reload are exact.
- **Data is clean and auditable:** pinned revision, contamination-screened, complete examples only, deterministic split and plan (plan hash recorded).
- **Run is robust:** resumable checkpoints every 100 steps; resume tested; dummy-batch, wall-time and resubmission handling in place; per-step metrics (loss, grad norm, LR, tokens/s, memory, gate stats).
- **Questions are measurable:** the loop benefit and gate openness are logged during training. The unlooped control config exists for a same-budget comparison. Benchmarks can be scored with the two switches on the same weights.
- **Fits the budget:** ~13–15 h on 4 GPUs (~55–60 GPU-hours) for 584.6M tokens.

## 5. Not done yet / open
- Main run: submitted only (job 124434, pending).
- Control run: not launched.
- Benchmark sweeps: deferred.
- After training: generation and answer-extraction smoke test on held-out val with the trained checkpoint.
- Known limitations:
  - HF `generate` is slow for long AIME traces; there is no vLLM support for this architecture.
  - The model is trained up to 24,576 tokens, while Evalchemy-style 32,768-token generation slightly exceeds Qwen2.5's 32k position limit.
  - GPU run-to-run nondeterminism (flash-attention backward) means runs are not bitwise reproducible.

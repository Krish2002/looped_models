#!/bin/bash
#SBATCH -J loopft-preflight
#SBATCH -p gpu
#SBATCH -A p26037
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 03:00:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/preflight_%j.log
# One allocation for all pre-launch GPU checks + profiling (each step is independent; status summarised at the end).
set -uo pipefail
source /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/slurm/env.sh
STEPS=${STEPS:-"verify fsdp smoke eval profile"}
declare -A RC
T="torchrun --standalone --nproc_per_node 4"
run() { local name=$1; shift; echo; echo "################ $name: $* ($(date -Is))"; "$@"; RC[$name]=$?; echo "################ $name rc=${RC[$name]} ($(date -Is))"; }

if [[ $STEPS == *verify* ]]; then
  run verify env CUDA_VISIBLE_DEVICES=0 python scripts/verify_conversion.py --out runs/verify
fi
if [[ $STEPS == *fsdp* ]]; then
  run fsdp_grads $T scripts/test_fsdp_grads.py --out runs/verify/fsdp_grad_test.json
fi
if [[ $STEPS == *smoke* ]]; then
  rm -rf runs/smoke_a runs/smoke_b
  SM="--max_seq_len 4096 --micro_tokens 8192 --grad_accum 2 --epochs 1 --max_steps 6 --save_every 3 --eval_every 3 --val_subset 32"
  run smoke_a $T scripts/train.py --config configs/main_looped.json $SM --out runs/smoke_a
  run smoke_b1 $T scripts/train.py --config configs/main_looped.json $SM --out runs/smoke_b --stop_after_steps 3
  run smoke_b2 $T scripts/train.py --config configs/main_looped.json $SM --out runs/smoke_b
  run smoke_cmp python - <<'PY'
import json, sys
from safetensors.torch import load_file
L = lambda p: {d["step"]: d for d in map(json.loads, open(p)) if "loss" in d}
a, b = L("runs/smoke_a/metrics.jsonl"), L("runs/smoke_b/metrics.jsonl")
for s in sorted(a): print(s, a[s]["loss"], b[s]["loss"], a[s]["grad_norm"], b[s]["grad_norm"])
wa = load_file("runs/smoke_a/export/epoch1_step6/model.safetensors"); wb = load_file("runs/smoke_b/export/epoch1_step6/model.safetensors")
d = max((wa[k].float() - wb[k].float()).abs().max().item() for k in wa)
dl = max(abs(a[s]["loss"] - b[s]["loss"]) for s in a)
print("RESUME max|dloss|", dl, "max|dW| (bf16 export)", d)
json.dump({"max_abs_loss_diff": dl, "max_abs_weight_diff": d}, open("runs/smoke_b/resume_vs_uninterrupted.json", "w"))
PY
fi
if [[ $STEPS == *eval* ]]; then
  E="scripts/eval_math.py --ckpt runs/smoke_a/export/epoch1_step6 --bench val gsm8k --limit 8 --max_new_tokens 768 --batch_size 4"
  run eval_p3 $T $E --tag _smoke
  run eval_identity $T $E --identity_gates --tag _smoke
  run eval_p1 $T $E --passes 1 --tag _smoke
fi
if [[ $STEPS == *profile* ]]; then
  for P in "24576 32768" "24576 49152" "24576 65536" "16384 32768"; do
    set -- $P
    run prof_L$1_M$2 $T scripts/train.py --config configs/main_looped.json --profile true --max_steps 4 --grad_accum 2 \
        --max_seq_len $1 --micro_tokens $2 --out runs/profile/L$1_M$2
  done
fi
echo; echo "== SUMMARY"; for k in "${!RC[@]}"; do echo "$k rc=${RC[$k]}"; done

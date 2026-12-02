#!/bin/bash
#SBATCH -J loopft-verify-cpu
#SBATCH -p shared-cpu
#SBATCH -A p26037
#SBATCH -c 64
#SBATCH --mem=300G
#SBATCH -t 04:00:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/verify_cpu_%j.log
# CPU (x86) dry-run of the verification suite on the real checkpoint (fp32-exact parity, script sanity).
set -euo pipefail
cd /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HOME=$PWD/.hf_home OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK TOKENIZERS_PARALLELISM=false
echo "== $(date -Is) $(hostname)"
env/login-x86/bin/python scripts/verify_conversion.py --device cpu --out runs/verify_cpu --steps 4 "$@"

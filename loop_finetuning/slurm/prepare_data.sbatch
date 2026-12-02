#!/bin/bash
#SBATCH -J loopft-prep
#SBATCH -p shared-cpu
#SBATCH -A p26037
#SBATCH -c 48
#SBATCH --mem=200G
#SBATCH -t 03:00:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/prepare_data_%j.log
# Data preparation runs offline on an x86 CPU node with the x86 tooling env (env/login-x86).
set -euo pipefail
cd /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
echo "== $(date -Is) $(hostname) job=$SLURM_JOB_ID"
env/login-x86/bin/python scripts/prepare_data.py "$@"
echo "== done $(date -Is)"

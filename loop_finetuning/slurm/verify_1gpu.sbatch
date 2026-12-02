#!/bin/bash
#SBATCH -J loopft-verify
#SBATCH -p shared-gpu
#SBATCH -A p26037
#SBATCH --gres=gpu:1
#SBATCH -c 32
#SBATCH --mem=200G
#SBATCH -t 01:30:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/verify_%j.log
set -euo pipefail
source /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/slurm/env.sh
python scripts/verify_conversion.py "$@"

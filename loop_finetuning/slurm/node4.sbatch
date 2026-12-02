#!/bin/bash
#SBATCH -J loopft-4gpu
#SBATCH -p gpu
#SBATCH -A p26037
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/node4_%j.log
# Generic 1-node / 4-GPU launcher:  sbatch slurm/node4.sbatch <command ...>
set -euo pipefail
source /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/slurm/env.sh
echo "== cmd: $*"
eval "$@"

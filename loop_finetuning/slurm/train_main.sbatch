#!/bin/bash
#SBATCH -J loopft-main
#SBATCH -p gpu
#SBATCH -A p26037
#SBATCH -N 1
#SBATCH --gres=gpu:4
#SBATCH --exclusive
#SBATCH -t 1-12:00:00
#SBATCH -o /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/logs/train_%x_%j.log
# Main looped SFT (or the control with CFG=configs/control_unlooped.json). Stops cleanly ~25 min before the
# wall-time limit after writing a complete checkpoint, then re-submits itself; the next job resumes from the
# latest COMPLETE checkpoint and continues the deterministic step plan (no duplicated / skipped examples).
set -uo pipefail
SCRIPT=/gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/slurm/train_main.sbatch
source /gpfs/work/p26037/p26037shrm/phd/looped_models/loop_finetuning/slurm/env.sh
CFG=${CFG:-configs/main_looped.json}
OUT=$(python -c "import json;print(json.load(open('$CFG'))['out'])")
mkdir -p "$OUT"
END=$(squeue -h -j "$SLURM_JOB_ID" -o %e)
LIMIT_MIN=$(( ( $(date -d "$END" +%s) - $(date +%s) ) / 60 - 25 ))
CMD="torchrun --standalone --nproc_per_node 4 scripts/train.py --config $CFG --time_limit_min $LIMIT_MIN"
echo "$(date -Is) job=$SLURM_JOB_ID node=$(hostname) cfg=$CFG end=$END cmd: $CMD" | tee -a "$OUT/launches.log"
$CMD
RC=$?
echo "$(date -Is) job=$SLURM_JOB_ID exit=$RC" | tee -a "$OUT/launches.log"
if [[ ! -f $OUT/DONE && $RC -eq 0 && ${AUTO_RESUBMIT:-1} == 1 ]]; then
  NEW=$(sbatch --parsable --export=ALL,CFG=$CFG --dependency=afterany:$SLURM_JOB_ID "$SCRIPT")
  echo "$(date -Is) resubmitted continuation job $NEW" | tee -a "$OUT/launches.log"
fi

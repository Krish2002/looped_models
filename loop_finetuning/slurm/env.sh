# Common runtime environment for GPU jobs (aarch64 GH200 nodes, offline).
ROOT=/gpfs/work/p26037/p26037shrm/phd/looped_models
EXP=$ROOT/loop_finetuning
set +u; source "$ROOT/envs/inkling-vllm/bin/activate"; set -u   # torch 2.14 cu132, transformers 5.24.1 (reused read-only)
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=$EXP/.hf_home                 # dynamic-module cache for trust_remote_code loads
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=8
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=$EXP/src${PYTHONPATH:+:$PYTHONPATH}
cd "$EXP"
echo "== $(date -Is) host=$(hostname) job=${SLURM_JOB_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none}"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
python -c "import torch, transformers; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'transformers', transformers.__version__, 'gpus', torch.cuda.device_count())"

set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv -l 5 > outputs/budget_scaling/qwen3_4b/jobs/gpu_${SLURM_JOB_ID}.csv &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
python -m scripts.budget_scaling smoke
python -m scripts.budget_scaling dev
python -m scripts.budget_scaling freeze
python -m scripts.budget_scaling test

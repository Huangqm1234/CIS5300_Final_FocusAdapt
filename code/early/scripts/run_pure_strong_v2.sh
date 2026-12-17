set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
nvidia-smi --query-gpu=timestamp,index,uuid,name,memory.total,memory.used,utilization.gpu --format=csv -l 5 > outputs/budget_scaling_v2/qwen3_4b/jobs/gpu_${SLURM_JOB_ID}.csv &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
python -m scripts.run_pure_strong_v2 smoke
python -m scripts.run_pure_strong_v2 dev
python -m scripts.run_pure_strong_v2 freeze
python -m scripts.run_pure_strong_v2 test

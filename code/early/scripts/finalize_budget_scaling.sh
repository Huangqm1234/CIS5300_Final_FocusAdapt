set -euo pipefail
cd "$(dirname "$0")/.."

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
python -m scripts.analyze_budget_scaling
python -m unittest discover -s tests -v > outputs/budget_scaling/qwen3_4b/setup/final_unit_tests.log 2>&1
git diff --check > outputs/budget_scaling/qwen3_4b/setup/final_diff_check.log 2>&1

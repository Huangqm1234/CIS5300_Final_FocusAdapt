set -euo pipefail
source "$(dirname "$0")/env.sh"
export PHASE15_OUT="${1:-$PWD/results_1_5}"
if [[ ! -f "$PHASE15_OUT/summary.json" ]]; then
    for method in simple strong_v1 strong_v2; do
        if [[ ! -s "$PHASE15_OUT/teachers/$method.scores.json" ]]; then
            python -u -m phase15.teachers
            break
        fi
    done
    python -u -m phase15.selection
    python -u -m phase15.students
fi
python -m phase15.verify

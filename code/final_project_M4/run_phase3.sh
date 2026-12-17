set -euo pipefail
source "$(dirname "$0")/env.sh"
export P3_OUT="${1:-$PWD/results_3}"
python -c 'from phase3.common import dataset; dataset()'
run_stage() {
    python -u -m "phase3.$1" 2>&1 | tee -a "$P3_OUT/diagnostics/$1.log"
}
if [[ ! -f "$P3_OUT/diagnostics/offline.json" ]]; then run_stage offline; fi
if [[ ! -f "$P3_OUT/training/complete.json" ]]; then run_stage train; fi
if [[ ! -f "$P3_OUT/complete.json" ]]; then run_stage search; fi
run_stage verify
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/focusadapt-mpl}"
run_stage plot

set -euo pipefail
source "$(dirname "$0")/env.sh"
export PHASE2_OUT="${1:-$PWD/results_2}"
mkdir -p "$PHASE2_OUT/diagnostics"
python -u -m phase2.search 2>&1 | tee -a "$PHASE2_OUT/diagnostics/runtime.log"
python -m phase2.verify
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/focusadapt-mpl}" python -m phase2.plot

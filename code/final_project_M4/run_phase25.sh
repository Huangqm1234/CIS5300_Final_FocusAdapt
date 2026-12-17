set -euo pipefail
source "$(dirname "$0")/env.sh"
export P25_OUT="${1:-$PWD/results_2_5}"
python -c 'from phase25.common import dataset; dataset()'
mkdir -p "$P25_OUT/diagnostics"
if [[ ! -f "$P25_OUT/diagnostics/nli.json" ]]; then
 python -u -m phase25.probe 2>&1 | tee -a "$P25_OUT/diagnostics/probe.log"
fi
python -u -m phase25.driver 2>&1 | tee -a "$P25_OUT/diagnostics/runtime.log"
python -m phase25.verify
MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/focusadapt-mpl}" python -m phase25.plot
python -m phase25.report

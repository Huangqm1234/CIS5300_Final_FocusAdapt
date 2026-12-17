set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MPLCONFIGDIR=/tmp/phase5-mpl
mkdir -p phase5/logs
exec 9>phase5/logs/runner.lock
flock -n 9
stage() {
  echo "$(date -u +%FT%TZ) $1" | tee -a phase5/logs/timeline.log
  python -u -m "phase5.$1" 2>&1 | tee -a "phase5/logs/$1.log"
}
stage seal
if [[ ! -f phase5/results/complete.json ]]; then stage screen; fi
if [[ ! -f phase5/results/judge/complete.json ]]; then stage judge; fi
stage tables
stage figures
stage cases

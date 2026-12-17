set -euo pipefail
source "$(dirname "$0")/../env.sh"
export MPLCONFIGDIR=/tmp/m4p4-mpl
mkdir -p phase4/results/logs
exec 9>phase4/results/logs/runner.lock
flock -n 9
stage() {
  echo "$(date -u +%FT%TZ) $1" | tee -a phase4/results/logs/timeline.log
  local module="$1"
  if [[ "$1" = judge ]]; then module=stream; fi
  if [[ "$1" = verify ]]; then module=replay; fi
  python -u -m "phase4.$module" 2>&1 | tee -a "phase4/results/logs/$1.log"
}
stage common
for name in teachers soft hard freeze dev judge analysis plots verify; do
  if [[ ! -f "phase4/results/$name/complete.json" ]]; then stage "$name"; fi
done

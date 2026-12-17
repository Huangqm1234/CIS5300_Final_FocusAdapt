set -euo pipefail
source "$(dirname "$0")/env.sh"
out="${1:-runs/phase1}"
config="${2:-phase1.yaml}"
if [[ -f "$out/summary.json" ]]; then
    echo "Completed directory already exists. Choose a fresh output directory." >&2
    exit 1
fi
python -u -m m4.generate --out "$out" --config "$config"
python -u -m m4.train --out "$out" --config "$config"
python -m m4.verify --out "$out"

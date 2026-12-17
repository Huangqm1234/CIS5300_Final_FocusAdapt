set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
SECONDS=0
status=0
python -u -m scripts.m3_trial \
  "$1" "${2:-plan}" "${3:-wiki_6596}" "${4:-300}" || status=$?
python - "$1" "$SECONDS" "$status" <<'PY'
import json
from pathlib import Path
import sys

output, elapsed, code = sys.argv[1:]
result = dict(wall_seconds=int(elapsed), limit_seconds=None, exit_code=int(code),
              status="complete" if code == "0" else "failed",
              scope="generation, model loading, and all ten evaluation metrics")
Path(output + ".timing.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result))
PY
exit "$status"

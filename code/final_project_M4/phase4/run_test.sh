set -euo pipefail
source "$(dirname "$0")/../env.sh"
python -u -m phase4.evaluate_test "$@"

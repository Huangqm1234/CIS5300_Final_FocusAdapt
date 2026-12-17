set -e
cd "$(dirname "$0")/.."
source env.sh
python -u -m phase6.run "$@"

set -e
cd "$(dirname "$0")/.."
source env.sh
python -u -m phase6.experiment
python -m phase6.audit

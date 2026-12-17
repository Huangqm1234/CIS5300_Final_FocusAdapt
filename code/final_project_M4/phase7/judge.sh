set -e
cd "$(dirname "$0")/.."
source env.sh
for s in dev test; do
    python -u -m phase7.judge "$s"
done

#!/usr/bin/env bash
# Run GNN evaluation from WSL, connecting to Docker PostgreSQL on the Windows host.
# Usage: bash run_gnn_wsl.sh [kfold|clinical]  (default: kfold)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Use the Linux-native venv (PyTorch .so files can't load from Windows NTFS mounts).
# Falls back to the Windows-mounted .venv_wsl for non-torch packages.
VENV="$HOME/venv_ddi"
MODE="${1:-kfold}"

# Load credentials from .env so Python's os.getenv() finds them even if
# python-dotenv is not installed in the venv.
ENV_FILE="$SCRIPT_DIR/.env"
if [ -f "$ENV_FILE" ]; then
    # Export VAR=value lines; skip comments and blank lines
    set -a
    # Strip Windows \r line endings before sourcing
    # shellcheck disable=SC1090
    source <(grep -E '^[A-Z_]+=.+' "$ENV_FILE" | tr -d '\r')
    set +a
fi

# Docker Desktop mirrors Windows host ports to WSL2 localhost.
# Try localhost first; fall back to host.docker.internal, then the WSL2 nameserver.
if timeout 3 bash -c 'echo > /dev/tcp/localhost/5435' 2>/dev/null; then
    DB_HOST_RESOLVED="localhost"
elif grep -q "host.docker.internal" /etc/hosts 2>/dev/null; then
    DB_HOST_RESOLVED=$(grep "host.docker.internal" /etc/hosts | awk '{print $1}' | head -1)
else
    DB_HOST_RESOLVED=$(grep nameserver /etc/resolv.conf | awk '{print $2}' | head -1)
fi

echo "DB host: $DB_HOST_RESOLVED"
echo "Mode:    $MODE"
echo ""

# DB_HOST exported here overrides the 127.0.0.1 default in config.py.
# load_dotenv(..., override=False) in config.py will not overwrite it.
export DB_HOST="$DB_HOST_RESOLVED"
export PYTHONPATH="$SCRIPT_DIR"

source "$VENV/bin/activate"

if [ "$MODE" = "clinical" ]; then
    python -m src.evaluation.evaluate_gnn_clinical
else
    python -m src.evaluation.evaluate_gnn_kfold
fi

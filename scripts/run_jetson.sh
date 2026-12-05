#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

if [ ! -f .venv/bin/activate ]; then
  echo "missing .venv; run scripts/setup_jetson.sh first" >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv/bin/activate
export PJ03_PROFILE=jetson
role="${1:-auto}"
exec python -m orchestrator.run --role "$role"

#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

if [ -f .venv/bin/activate ]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

export PJ03_PROFILE="${PJ03_PROFILE:-jetson-fast}"
python -m perception.export_trt --all "$@"

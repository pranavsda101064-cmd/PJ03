#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

if ! command -v python3 >/dev/null 2>&1; then
  echo "python3 is required"
  exit 1
fi

python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip

if ! python -c "import torch" >/dev/null 2>&1; then
  echo "NVIDIA JetPack PyTorch is required."
  echo "Install the torch and torchvision wheels for this JetPack release, then rerun this script."
  echo "Do not install generic PyPI torch on Jetson."
  exit 1
fi

python -m pip install -r requirements-jetson.txt
python scripts/bootstrap.py --json

if [ "${1:-}" = "--export-engines" ]; then
  python scripts/bootstrap.py --export-engines
fi

echo "Ready. Start with: python -m orchestrator.run --role auto"

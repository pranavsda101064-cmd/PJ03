#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"
cd "$repo"

install_venv=0
export_engines=0
for arg in "$@"; do
  case "$arg" in
    --install-venv) install_venv=1 ;;
    --export-engines) export_engines=1 ;;
    *)
      echo "unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if ! python3 -m venv --help >/dev/null 2>&1; then
  if [ "$install_venv" -eq 1 ]; then
    sudo apt-get update
    sudo apt-get install -y python3.12-venv python3-pip
  else
    echo "python3-venv is missing. Rerun with --install-venv or install python3.12-venv." >&2
    exit 1
  fi
fi

if [ -d .venv ]; then
  if ! grep -q 'include-system-site-packages = true' .venv/pyvenv.cfg 2>/dev/null; then
    echo "existing .venv does not expose system site packages." >&2
    echo "Remove .venv inside this workspace and rerun setup." >&2
    exit 1
  fi
else
  python3 -m venv --system-site-packages .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel

if ! python -m pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple; then
  echo "torch resolution failed; retrying with explicit dependencies" >&2
  python -m pip install --no-deps torch torchvision \
    --index-url https://download.pytorch.org/whl/cu132 \
    --extra-index-url https://pypi.org/simple
  python -m pip install filelock typing_extensions sympy networkx jinja2 markupsafe mpmath fsspec numpy pillow
fi

if ! python -m pip install nvidia-cudnn-cu13 nvidia-nccl-cu13 nvidia-cusparselt-cu13 nvidia-nvshmem-cu13; then
  echo "warning: one or more NVIDIA runtime wheels were not installed" >&2
fi

python - <<'PY'
import torch

print("torch:", torch.__version__)
print("cuda:", torch.version.cuda)
print("available:", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is not available in this environment")
print("device:", torch.cuda.get_device_name(0))
print("arch list:", torch.cuda.get_arch_list())
x = torch.randn(2048, 2048, device="cuda")
y = x @ x
torch.cuda.synchronize()
print("matmul:", float(y.abs().sum()))
PY

if ! python -c "import tensorrt; print('TensorRT', tensorrt.__version__)"; then
  echo "warning: TensorRT Python bindings are not visible in this venv" >&2
fi

python -m pip install -r requirements-jetson.txt
python -m pip install --no-deps --no-build-isolation -e .

python - <<'PY'
import cv2

print("opencv:", cv2.__version__)
if not hasattr(cv2, "FaceDetectorYN_create") and not hasattr(cv2, "FaceDetectorYN"):
    raise SystemExit("OpenCV FaceDetectorYN is missing")
PY

python scripts/bootstrap.py --json

if [ "$export_engines" -eq 1 ]; then
  python scripts/bootstrap.py --export-engines
fi

echo "Ready. Start with: scripts/run_jetson.sh perception"

#!/usr/bin/env bash
set -uo pipefail

repo="$(cd "$(dirname "$0")/.." && pwd)"

section() {
  printf '\n== %s ==\n' "$1"
}

section "system"
uname -a || true
cat /etc/os-release 2>/dev/null || true
cat /etc/nv_tegra_release 2>/dev/null || true
printf 'kernel: '
uname -r || true

section "python"
python3 --version 2>&1 || true
python3 -m pip --version 2>&1 || true
python3 -m venv --help >/dev/null 2>&1 && echo "venv: available" || echo "venv: missing"
python3 - <<'PY' || true
import importlib.util
import platform
import sys

print("python:", platform.python_version())
for name in ("torch", "torchvision", "cv2", "numpy", "ultralytics", "tensorrt", "onnx"):
    spec = importlib.util.find_spec(name)
    if spec is None:
        print(f"{name}: missing")
        continue
    module = __import__(name)
    print(f"{name}: {getattr(module, '__version__', 'installed')}")
PY

section "cuda"
printf 'CUDA_HOME=%s\n' "${CUDA_HOME:-}"
printf 'PATH=%s\n' "${PATH:-}"
printf 'LD_LIBRARY_PATH=%s\n' "${LD_LIBRARY_PATH:-}"
python3 - <<'PY' || true
import importlib.util
if importlib.util.find_spec("torch") is None:
    raise SystemExit(0)
import torch
print("torch:", torch.__version__)
print("cuda available:", torch.cuda.is_available())
print("cuda version:", torch.version.cuda)
if torch.cuda.is_available():
    print("device:", torch.cuda.get_device_name(0))
    print("arch list:", torch.cuda.get_arch_list())
PY

section "tools"
for tool in nvpmodel tegrastats nvidia-smi ffmpeg ffprobe trtexec gst-inspect-1.0; do
  if command -v "$tool" >/dev/null 2>&1; then
    printf '%s: %s\n' "$tool" "$(command -v "$tool")"
  else
    printf '%s: missing\n' "$tool"
  fi
done

section "power"
nvpmodel -q 2>&1 || true
if command -v tegrastats >/dev/null 2>&1; then
  if command -v timeout >/dev/null 2>&1; then
    timeout 3s tegrastats --interval 1000 2>/dev/null | head -n 1 || true
  else
    tegrastats --interval 1000 2>/dev/null | head -n 1 || true
  fi
fi
nvidia-smi 2>&1 | head -n 20 || true

section "video devices"
find /dev -maxdepth 1 -name 'video*' -print 2>/dev/null || true

section "llm"
if command -v ollama >/dev/null 2>&1; then
  ollama --version 2>&1 || true
  ollama list 2>&1 || true
  ollama ps 2>&1 || true
else
  echo "ollama: missing"
fi
if command -v llama-server >/dev/null 2>&1; then
  printf 'llama-server: %s\n' "$(command -v llama-server)"
else
  echo "llama-server: missing"
fi

section "resources"
df -h "$repo" 2>/dev/null || true
free -h 2>/dev/null || true

section "workspace"
printf 'repo=%s\n' "$repo"
ls -la "$repo" 2>/dev/null || true
find "$repo/models" -maxdepth 1 -type f -printf '%f %s\n' 2>/dev/null | sort || true
for weight in yolo11n.pt yolo11n-pose.pt yolov8s-worldv2.pt yoloe-11s-seg.pt; do
  if [ -f "$repo/$weight" ]; then
    printf '%s %s\n' "$weight" "$(stat -c %s "$repo/$weight")"
  fi
done
find "$repo/data/evidence" -maxdepth 1 -type f -printf '%f %s\n' 2>/dev/null || true

# Jetson setup and verification

Target board: NVIDIA Jetson Orin Nano Super, 8 GB unified memory, 15W power mode.

Recorded board baseline:

- Ubuntu 24.04.4 LTS
- L4T R39.2.1, JetPack 7.2
- CUDA 13.2
- TensorRT 10.16.2.10
- DeepStream 9.1.0
- Python 3.12.3
- GPU architecture sm_87
- No `/dev/video*` device is present. Use the sample video or an RTSP feed until a camera is connected.

All work stays inside the shared workspace:

```bash
cd /home/l2m/pranav_physical_ai
```

Do not delete or overwrite other work on the shared board. Do not change the 15W power mode.

## 1. Clone or update

```bash
git fetch origin
git checkout main
git pull --ff-only origin main
```

## 2. Probe the board

The probe is read-only. It prints the OS, L4T release, Python, installed packages, CUDA, TensorRT, tools, power mode, tegrastats, video devices, disk, RAM, workspace files, and model files.

```bash
bash scripts/jetson_probe.sh
```

Save the output before setup so the starting state is known.

## 3. Create the environment

The setup script creates the workspace `.venv` with `--system-site-packages` so the JetPack TensorRT bindings stay visible. It installs the PyTorch cu132 wheels, NVIDIA runtime wheels, and perception requirements. It also installs the project editable so `common`, `perception`, and `brain` import from the workspace.

```bash
bash scripts/setup_jetson.sh --install-venv
```

Use the venv for every later command:

```bash
source .venv/bin/activate
```

If venv support is already installed, omit `--install-venv`.

The PyTorch install path is:

```bash
pip install torch torchvision \
  --index-url https://download.pytorch.org/whl/cu132 \
  --extra-index-url https://pypi.org/simple
```

Do not install generic PyPI torch. It does not provide the Jetson CUDA build.

## 4. Copy assets from the laptop

The detector and classifier weights are tracked in Git. The face models, pose weights, and sample video are not.

From Windows PowerShell in the repository root:

```powershell
.\scripts\copy_jetson_assets.ps1 -JetsonHost 100.118.166.8 -User l2m
```

The helper copies:

```text
models/face_detection_yunet_2023mar.onnx
models/face_recognition_sface_2021dec.onnx
yolo11n-pose.pt
data/evidence/track_demo.mp4 -> data/evidence/jetson_sample.mp4
```

Set a different destination with `-Destination` if the workspace path changes.

## 5. Verify the environment

```bash
python scripts/verify_jetson.py --json --output docs/jetson_verify.json
```

The script checks:

- Python version is in the supported range 3.10 to 3.13.
- torch imports, CUDA is available, the device is reported, and a real CUDA matmul runs.
- TensorRT imports and reports its version.
- OpenCV imports and provides the YuNet face detector.
- Detector, classifier, pose, face, and sample source files exist.
- ffmpeg, tegrastats, and nvpmodel are visible.
- The configured Jetson URL and auth token are present.

A missing TensorRT binding is a blocking failure for TensorRT export. Recheck that the venv uses system site packages.

## 6. Run perception

Start the perception node with the Jetson profile:

```bash
scripts/run_jetson.sh perception
```

The script activates `.venv`, sets `PJ03_PROFILE=jetson`, and runs:

```bash
python -m orchestrator.run --role perception
```

The Jetson profile uses `data/evidence/jetson_sample.mp4` until a camera is connected. It runs the detector on the GPU, keeps pose throttled, and binds the API to the configured LAN address.

Check the API locally:

```bash
curl -H "Authorization: Bearer $PJ03_AUTH_TOKEN" http://127.0.0.1:8001/health
```

If the token is still the placeholder in `configs/network.yaml`, set it before starting:

```bash
export PJ03_AUTH_TOKEN=replace-with-a-local-token
```

## 7. Connect the laptop brain

On the laptop, point the brain at the board:

```powershell
$env:PJ03_JETSON_URL = "http://100.118.166.8:8001"
$env:PJ03_AUTH_TOKEN = "replace-with-a-local-token"
```

The default in `configs/network.yaml` is already `http://100.118.166.8:8001`. The environment variables override it without editing tracked files.

Start the laptop stack:

```powershell
.\.venv\Scripts\python.exe -m orchestrator.run --role brain-node
```

Do not use `run_laptop.ps1` for this setup. The `laptop` role starts a local perception service too. The `brain-node` role runs only the brain, AirLLM service, and dashboard against the Jetson.

The Jetson runs perception only. The laptop runs the brain, vision model, memory, voice, and dashboard.

## 8. Benchmark

Run the live perception benchmark on the board:

```bash
python -m bench.benchmark --live --live-seconds 60 --skip-brain --output-dir docs
```

This reports measured camera FPS, processing FPS, latency, frame age, estimated dropped frames, reconnects, GPU use, temperature, and power.

Run the still-image stage benchmark with the tracked sample image:

```bash
python -m bench.benchmark --source tests/data/messi5.jpg --frames 30 --skip-brain --output-dir docs
```

The report includes detect, track, face, pose, combined end to end, CPU, RAM, GPU, and tegrastats power data. Build TensorRT engines before using engine weights so the numbers describe the final deployment.

## 9. TensorRT export

Build engines on the board. Engines are specific to the JetPack version and GPU.

```bash
python perception/export_trt.py --weights models/detector_v2_best.pt --imgsz 640
python perception/export_trt.py --weights yolo11n-pose.pt --imgsz 640
python perception/export_trt.py --weights models/classifier_animals92.pt --imgsz 224
```

Or run the setup script with export enabled:

```bash
bash scripts/setup_jetson.sh --export-engines
```

Update `configs/profiles/jetson.yaml` with the engine paths after the export succeeds.

## 10. Troubleshooting

- `tegrastats` works but `nvidia-smi` does not. This is normal on Jetson. Recon and benchmarks fall back to tegrastats.
- `import tensorrt` fails inside the venv. Recreate `.venv` with `--system-site-packages`.
- CUDA is reported but the matmul fails. Check the NVIDIA runtime wheels and rerun `scripts/setup_jetson.sh`.
- The camera source is missing. Confirm `data/evidence/jetson_sample.mp4` exists or switch the profile to RTSP.
- The laptop cannot reach the API. Confirm both devices are on the same network and the auth token matches.

## 11. Acceptance

- `bash scripts/jetson_probe.sh` records the board state.
- `python scripts/verify_jetson.py` passes.
- Perception starts with `scripts/run_jetson.sh perception` and serves `/health`.
- The laptop reaches `/health`, `/state`, and `/snapshot` with the token.
- The live benchmark writes measured numbers to `docs/benchmarks.json` and `docs/benchmarks.md`.
- TensorRT engines are built on the board and the profile uses them.

# Jetson auto setup

The project detects whether it is running on a laptop or a Jetson. The same command is used on both:

```text
python -m orchestrator.run --role auto
```

On Windows:

```powershell
.\scripts\run_auto.ps1
```

## What auto does

- On a Jetson, starts the perception node and selects the `jetson` profile.
- On a laptop, checks for a reachable Jetson. If found, starts the brain and dashboard and points them at the Jetson.
- On a laptop with no Jetson, starts the full local stack.
- Probes webcams before falling back to RTSP or the sample file.
- Keeps the model manager and VLM on the laptop. The Jetson only runs perception.

## First check

```bash
python scripts/bootstrap.py --json
```

The output reports:

- machine and profile
- Python version
- Jetson and JetPack
- CUDA and TensorRT
- detected webcams
- model files present

## Jetson native setup

1. Confirm the board:

```bash
cat /etc/nv_tegra_release
python3 --version
nvpmodel -q
tegrastats
```

2. Create the environment:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
```

3. Install the NVIDIA JetPack PyTorch and torchvision wheels for the installed JetPack release. Do not install generic PyPI torch.

4. Install perception dependencies:

```bash
pip install -r requirements-jetson.txt
```

Or run the guarded setup script after installing JetPack torch:

```bash
bash scripts/setup_jetson.sh --export-engines
```

5. Fetch the face and pose assets that are not stored in Git:

```text
models/face_detection_yunet_2023mar.onnx
models/face_recognition_sface_2021dec.onnx
yolo11n-pose.pt
```

6. Build TensorRT engines on the board:

```bash
python perception/export_trt.py --weights models/detector_v2_best.pt --imgsz 640
python perception/export_trt.py --weights yolo11n-pose.pt --imgsz 640
python perception/export_trt.py --weights models/classifier_animals92.pt --imgsz 224
```

7. Update the Jetson profile to use the engine files if you want TensorRT instead of PyTorch.

8. Start:

```bash
python -m orchestrator.run --role auto
```

## Laptop and Jetson together

Set the Jetson address on the laptop:

```yaml
network:
  jetson_url: "http://JETSON_LAN_IP:8001"
```

Or set:

```powershell
$env:PJ03_JETSON_URL = "http://JETSON_LAN_IP:8001"
```

For a USB-C Ethernet gadget, the Jetson is commonly at `192.168.55.1`; the auto role already checks that candidate. The laptop must be on the same private network as the Jetson.

Start the laptop:

```powershell
.\scripts\run_auto.ps1
```

If the Jetson is reachable, the laptop starts only the brain, AirLLM, and dashboard. If it is not reachable, the laptop starts the local stack.

## Webcam

`camera.type: auto` probes webcam indices 0 to 7, then tries the configured RTSP URL, then the local file. A USB webcam plugged in later will be picked up after the camera reconnects.

For RTSP on Jetson, set a GStreamer pipeline in the Jetson profile. For USB webcams, the normal V4L2 path is used.

## Compatibility

- JetPack 6 and Python 3.10: native support.
- JetPack 5 and Python 3.8: use a Python 3.10 container or a compatibility patch.
- TensorRT engines are specific to the JetPack and GPU version. Build them on the board, never copy them between machines.

## Acceptance

- `python scripts/bootstrap.py --json` reports the correct profile.
- Webcam auto-detects.
- Jetson perception health is reachable from the laptop.
- Laptop auto chooses `brain-node` when the Jetson is reachable.
- Laptop auto chooses `laptop` when it is not.
- Detector and pose run at 15 FPS or better on the Jetson.
- TensorRT engines are built on the board.

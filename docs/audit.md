# Elephant Crossing Audit (2026-12-18)

## Scope
Laptop-first implementation on branch `feature/elephant-crossing` for railway elephant safety.

## Checks run
- `python -m pytest tests/test_configs.py tests/test_schemas.py -q` (21 passed)
- `.\.venv\Scripts\python.exe -m pytest tests/test_railway.py tests/test_tracker.py tests/test_schemas.py -q` (24 passed)
- `python -m compileall -q common perception orchestrator dashboard brain`
- Smoke inference through `PerceptionPipeline` with `models/elephant_crossing_best.pt` on a validation image.

## Measured model result
- Detector: `runs/detect/runs/detect/elephant_crossing/weights/best.pt` (copied to `models/elephant_crossing_best.pt`)
- Dataset: merged COCO elephant/train/person/cow subset + Ultralytics African Wildlife (7 classes)
- Val metrics: mAP50 0.794, mAP50-95 0.581, precision 0.784, recall 0.719
- Per-class AP50: elephant 0.765, train 0.778, person 0.759, cow 0.873

## Safety/accuracy audit
- No 90-99% claim is made. Elephant AP50 is 0.765 on mixed validation data.
- Railway alerts are deterministic rules over detector tracks; they are not safety-certified.
- Train incoming/static is heuristic from 2D motion/box growth/relative approach.
- Depth and speed are relative (not meters) without calibration.
- Identity uses BoT-SORT option + spatial memory duplicate suppression; IDSW not yet benchmarked on a labeled railway crossing clip.

## Runtime/perf audit
- Alert path is detector/tracker/rules only; face/pose/classifier/VLM can be disabled by profile.
- Laptop profile keeps heavy models CPU/GPU-constrained; 4GB VRAM policy remains.
- Full 10-minute no-network runtime proof was not completed in this session.

## Security/privacy audit
- No runtime cloud dependency added.
- Evidence/data remain local and ignored paths remain (`data/`, `models/` weights as configured).
- Existing dirty worktree changes were present before this task; no destructive git reset performed.

## Jetson readiness
- `feature/jetson-only` branch exists locally for Jetson-specific packaging.
- TensorRT export path exists in codebase; real Jetson benchmark/export still required on hardware.

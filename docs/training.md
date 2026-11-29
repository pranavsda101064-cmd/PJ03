# Training the PJ03 detector

PJ03 ships an 80 class COCO detector by default (`perception.yaml`
`detector.mode: coco`). Train a custom checkpoint when the class list in
`configs/training.yaml` differs from COCO, for example to add tiger, lion, or
deer. The runtime loads the trained weights through the same
`YoloDetector` factory. No cloud service is involved.

## Preflight

1. Install the perception extras and make sure Ultralytics can run on the
   laptop GPU.
2. Download and convert a dataset as described in `docs/datasets.md`.
3. Confirm `data/datasets/humans_animals/data.yaml` exists.
4. Close other GPU heavy apps. On the 4 GB laptop only one model should be
   resident, and Ollama or the vision service must be stopped during training.

## Validate the config without training

```powershell
python scripts/train_detector.py --config configs/training.yaml --dry-run
```

This prints the dataset path, class count, base weights, image size, epochs,
batch, device, output folder, and any errors or warnings. It does not import
torch and does not touch the GPU. A non zero exit code means the config is
invalid.

## Prepare the dataset

```powershell
python scripts/prepare_dataset.py --help
```

See `docs/datasets.md` for COCO and Open Images examples. Conversion is CPU
only and writes `images/{train,val,test}`, `labels/{train,val,test}`, and
`data.yaml`.

## Train

```powershell
python scripts/train_detector.py --config configs/training.yaml
```

The script uses the `detector` block from `configs/training.yaml`:

| Setting | Default | Meaning |
|---|---|---|
| base_weights | yolo11n.pt | Starting checkpoint |
| imgsz | 640 | Training image size |
| epochs | 50 | Maximum epochs |
| batch | 4 | Images per step |
| device | 0 | CUDA index, or cpu |
| freeze | 10 | Frozen backbone layers |
| patience | 10 | Early stop patience |
| workers | 2 | Data loader workers on Windows |
| amp | true | Mixed precision |
| project | runs/detect | Output root |
| name | humans_animals | Run folder name |
| export_onnx | true | Export after validation |
| export_imgsz | 640 | ONNX input size |

Artifacts land in `runs/detect/humans_animals/`:

```
weights/best.pt
weights/last.pt
results.csv
confusion_matrix.png
confusion_matrix_normalized.png
```

On Windows keep `workers: 2` or lower. Higher values can hang the loader when
the dataset sits on a slow disk.

## Evaluate

```powershell
python scripts/eval_detector.py `
  --weights runs/detect/humans_animals/weights/best.pt `
  --data data/datasets/humans_animals/data.yaml
```

The report prints precision, recall, mAP50, and mAP50-95 per class plus the
confusion matrix path. Use `--device cpu` to compare fairly with the Jetson CPU
fallback, or `--device 0` for the laptop GPU.

## Switch the runtime to the trained model

Edit `configs/perception.yaml` (owner approval required, this file is shared):

```yaml
detector:
  mode: custom
  weights: runs/detect/humans_animals/weights/best.pt
  classes: [person, elephant, cow, tiger, lion, deer, dog, cat, bear, zebra, giraffe, horse, sheep]
```

`mode: custom` uses plain YOLO with your weights. The detector keeps the class
filter from `classes`.

## 4 GB VRAM advice

The laptop has a 4 GB RTX 3050 Ti. These settings keep training inside the
budget and are the defaults:

- Use `yolo11n` or another nano model. Do not start with medium or large.
- Keep `imgsz: 640`. Drop to 512 if CUDA runs out of memory.
- Keep `batch: 4`. Drop to 2 only if needed, or raise to 8 if memory allows.
- Keep `amp: true` for mixed precision.
- Keep `freeze: 10` to reduce optimizer state for the backbone.
- Keep `workers: 2` on Windows.
- Stop Ollama and any loaded vision or text model before training. ModelManager
  keeps one GPU model resident at runtime, but training is a separate process.
- Watch `nvidia-smi --query-gpu=memory.used,memory.total --format=csv`.
- If a run still runs out of memory, lower `imgsz`, then `batch`, then switch
  `device: cpu` for a slow but safe smoke run.

## Open vocabulary without training

For a quick test of a new animal, `configs/perception.yaml` supports
open vocabulary modes:

```yaml
detector:
  mode: world
  world_weights: yolov8s-worldv2.pt
  prompts: [person, tiger, elephant, dog]
```

`mode: yoloe` uses `yoloe_weights` and text prompt embeddings, and falls back
to YOLOWorld when the YOLOE prompt path is unavailable. These modes download
their weights once at setup time, then run fully offline.

## Export for Jetson later

`train_detector.py` writes an ONNX file when `export_onnx` is true. When the
Jetson arrives, export TensorRT FP16 on the board with
`perception/export_trt.py` or `model.export(format="engine", half=True)`. The
weights and the class order must match the training run exactly.

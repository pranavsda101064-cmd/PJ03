"""Train YOLO11s on the full 26,050-image real elephant/train/forest corpus."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def _val_metrics(model: YOLO, data_yaml: str, split: str, imgsz: int) -> dict[str, float]:
    m = model.val(data=data_yaml, split=split, imgsz=imgsz, batch=8, device=0, workers=0, verbose=False)
    box = getattr(m, "box", None)
    return {
        "map50": round(float(getattr(box, "map50", 0.0)), 4),
        "map50_95": round(float(getattr(box, "map", 0.0)), 4),
        "precision": round(float(getattr(box, "mp", 0.0)), 4),
        "recall": round(float(getattr(box, "mr", 0.0)), 4),
    }


def _tree_fp(model: YOLO, root: Path, imgsz: int) -> dict[str, float | int]:
    val_lbl = root / "labels/val"
    val_img = root / "images/val"
    negs = []
    for lbl in val_lbl.glob("*.txt"):
        if lbl.stat().st_size == 0:
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = val_img / f"{lbl.stem}{ext}"
                if cand.is_file():
                    negs.append(cand)
                    break
    if not negs:
        return {"neg_images": 0, "fp_images": 0, "fp_rate": 0.0}
    fp_imgs = 0
    for img in negs:
        res = model.predict(str(img), conf=0.35, imgsz=imgsz, device=0, verbose=False)
        if res and res[0].boxes is not None and len(res[0].boxes) > 0:
            fp_imgs += 1
    return {
        "neg_images": len(negs),
        "fp_images": fp_imgs,
        "fp_rate": round(fp_imgs / max(1, len(negs)), 4),
    }


def main() -> int:
    root = Path(r"D:\Hackthon\pj03")
    data_yaml = str(root / "data/datasets/elephant_crossing/data.yaml")
    dataset_root = root / "data/datasets/elephant_crossing"
    src_weights = root / "models/elephant_crossing_best.pt"

    model = YOLO(str(src_weights))
    model.train(
        data=data_yaml,
        imgsz=512,
        batch=8,
        epochs=15,
        patience=6,
        device=0,
        workers=0,
        amp=True,
        lr0=0.002,
        lrf=0.01,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.45,
        mosaic=0.6,
        close_mosaic=4,
        mixup=0.05,
        project=str(root / "runs/detect"),
        name="indian_elephant_mega26k",
        exist_ok=True,
        save=True,
        plots=False,
        val=True,
    )

    best_pt = root / "runs/detect/indian_elephant_mega26k/weights/best.pt"
    eval_model = YOLO(str(best_pt))
    val_res = _val_metrics(eval_model, data_yaml, "val", 512)
    test_res = _val_metrics(eval_model, data_yaml, "test", 512)
    tree_res = _tree_fp(eval_model, dataset_root, 512)

    shutil.copy2(src_weights, root / "models/elephant_crossing_best_pre26k.pt")
    shutil.copy2(best_pt, src_weights)
    eval_model = YOLO(str(src_weights))
    eval_model.export(format="onnx", imgsz=512, simplify=True)

    report = {
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "corpus": {"train": 22709, "val": 2931, "test": 410, "total": 26050},
        "weights": "models/elephant_crossing_best.pt",
        "onnx": "models/elephant_crossing_best.onnx",
        "val": val_res,
        "test": test_res,
        "tree_fp": tree_res,
    }
    (root / "docs/training_mega26k_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("MEGA 26K REPORT:", json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

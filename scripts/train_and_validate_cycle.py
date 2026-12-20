"""Multi-stage training, validation, tree false-positive audit, and export pipeline."""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO


def _val_metrics(model: YOLO, data_yaml: str, split: str, imgsz: int) -> dict[str, float]:
    m = model.val(data=data_yaml, split=split, imgsz=imgsz, batch=4, device=0, workers=0, verbose=False)
    box = getattr(m, "box", None)
    return {
        "map50": round(float(getattr(box, "map50", 0.0)), 4),
        "map50_95": round(float(getattr(box, "map", 0.0)), 4),
        "precision": round(float(getattr(box, "mp", 0.0)), 4),
        "recall": round(float(getattr(box, "mr", 0.0)), 4),
    }


def _tree_false_positive_audit(model: YOLO, root: Path, imgsz: int) -> dict[str, float | int]:
    val_lbl = root / "labels/val"
    val_img = root / "images/val"
    neg_imgs: list[Path] = []
    for lbl in val_lbl.glob("*.txt"):
        if lbl.stat().st_size == 0:
            for ext in (".jpg", ".jpeg", ".png", ".webp"):
                cand = val_img / f"{lbl.stem}{ext}"
                if cand.is_file():
                    neg_imgs.append(cand)
                    break
    if not neg_imgs:
        return {"neg_images": 0, "false_positives": 0, "fp_rate": 0.0}
    fp_images = 0
    total_boxes = 0
    for img in neg_imgs:
        res = model.predict(str(img), conf=0.35, imgsz=imgsz, device=0, verbose=False)
        n_boxes = len(res[0].boxes) if res and res[0].boxes is not None else 0
        if n_boxes > 0:
            fp_images += 1
            total_boxes += n_boxes
    return {
        "neg_images": len(neg_imgs),
        "fp_images": fp_images,
        "fp_boxes": total_boxes,
        "fp_rate": round(fp_images / max(1, len(neg_imgs)), 4),
    }


def main() -> int:
    root = Path(r"D:\Hackthon\pj03")
    data_yaml = str(root / "data/datasets/elephant_crossing/data.yaml")
    dataset_root = root / "data/datasets/elephant_crossing"
    src_weights = root / "models/elephant_crossing_best.pt"
    report: dict[str, object] = {"started_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    # Stage 1: 45 epochs at 512px with forest/lighting augmentations
    print("=== STAGE 1: 512px Deep Fine-Tune (45 epochs) ===")
    m1 = YOLO(str(src_weights))
    m1.train(
        data=data_yaml,
        imgsz=512,
        batch=4,
        epochs=45,
        patience=15,
        device=0,
        workers=0,
        amp=True,
        lr0=0.004,
        cos_lr=True,
        hsv_h=0.015,
        hsv_s=0.65,
        hsv_v=0.45,
        mosaic=0.8,
        mixup=0.1,
        copy_paste=0.1,
        project=str(root / "runs/detect"),
        name="indian_elephant_stage1",
        exist_ok=True,
        save=True,
        plots=False,
        val=True,
    )
    stage1_best = root / "runs/detect/indian_elephant_stage1/weights/best.pt"
    m1_eval = YOLO(str(stage1_best))
    report["stage1_val"] = _val_metrics(m1_eval, data_yaml, "val", 512)
    report["stage1_test"] = _val_metrics(m1_eval, data_yaml, "test", 512)
    report["stage1_tree_fp"] = _tree_false_positive_audit(m1_eval, dataset_root, 512)
    print("Stage 1 report:", json.dumps(report["stage1_val"]), "tree_fp:", json.dumps(report["stage1_tree_fp"]))

    # Stage 2: 20 epochs high-res 640px polish (mosaic=0.0 for crisp localization)
    print("=== STAGE 2: 640px High-Res Polish (20 epochs) ===")
    m2 = YOLO(str(stage1_best))
    m2.train(
        data=data_yaml,
        imgsz=640,
        batch=4,
        epochs=20,
        patience=10,
        device=0,
        workers=0,
        amp=True,
        lr0=0.001,
        lrf=0.01,
        cos_lr=True,
        mosaic=0.0,
        mixup=0.0,
        project=str(root / "runs/detect"),
        name="indian_elephant_stage2",
        exist_ok=True,
        save=True,
        plots=False,
        val=True,
    )
    stage2_best = root / "runs/detect/indian_elephant_stage2/weights/best.pt"
    m2_eval = YOLO(str(stage2_best))
    report["stage2_val"] = _val_metrics(m2_eval, data_yaml, "val", 640)
    report["stage2_test"] = _val_metrics(m2_eval, data_yaml, "test", 640)
    report["stage2_tree_fp"] = _tree_false_positive_audit(m2_eval, dataset_root, 640)
    print("Stage 2 report:", json.dumps(report["stage2_val"]), "tree_fp:", json.dumps(report["stage2_tree_fp"]))

    # Pick better of Stage 1 vs Stage 2 by val mAP50-95
    s1_map = float(report["stage1_val"]["map50_95"])  # type: ignore[index]
    s2_map = float(report["stage2_val"]["map50_95"])  # type: ignore[index]
    winner = stage2_best if s2_map >= s1_map else stage1_best
    winner_imgsz = 640 if s2_map >= s1_map else 512
    report["winner"] = str(winner)
    report["winner_imgsz"] = winner_imgsz

    backup = root / "models/elephant_crossing_best_prev2.pt"
    if src_weights.is_file():
        shutil.copy2(src_weights, backup)
    shutil.copy2(winner, src_weights)
    print(f"Deployed winner {winner} -> {src_weights}")

    # Export ONNX
    win_model = YOLO(str(src_weights))
    onnx_out = win_model.export(format="onnx", imgsz=winner_imgsz, simplify=True)
    if onnx_out and Path(str(onnx_out)).is_file():
        shutil.copy2(str(onnx_out), root / "models/elephant_crossing_best.onnx")
        report["onnx"] = "models/elephant_crossing_best.onnx"

    # Stage 3: Train Asian/Indian vs African elephant classifier on archive/dataset
    cls_data = root / "archive/dataset"
    if (cls_data / "train/Asian").is_dir() and (cls_data / "test/Asian").is_dir():
        print("=== STAGE 3: Asian/Indian vs African Elephant Classifier ===")
        cls_model = YOLO("yolo11n-cls.pt")
        cls_model.train(
            data=str(cls_data),
            epochs=15,
            imgsz=224,
            batch=16,
            device=0,
            workers=0,
            amp=True,
            patience=5,
            project=str(root / "runs/classify"),
            name="asian_vs_african",
            exist_ok=True,
        )
        cls_best = root / "runs/classify/asian_vs_african/weights/best.pt"
        if cls_best.is_file():
            shutil.copy2(cls_best, root / "models/elephant_asian_cls.pt")
            cls_eval = YOLO(str(cls_best)).val(data=str(cls_data), split="test", imgsz=224, device=0)
            report["asian_classifier"] = {
                "top1": round(float(getattr(cls_eval, "top1", 0.0)), 4),
                "weights": "models/elephant_asian_cls.pt",
            }

    report["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    out_path = root / "docs/training_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TRAINING COMPLETE:", json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

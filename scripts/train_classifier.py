"""Train the PJ03 species classifier from a folder dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Train and evaluate a YOLO classification model."""
    parser = argparse.ArgumentParser(description="Train a species classifier")
    parser.add_argument("--data", default="data/datasets/classifier")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=224)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--project", default="runs/classify")
    parser.add_argument("--name", default="animals92")
    parser.add_argument("--model", default="yolo11n-cls.pt")
    parser.add_argument("--metrics-out", default="docs/classifier_metrics.json")
    args = parser.parse_args(argv)

    from ultralytics import YOLO

    model = YOLO(args.model)
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        project=args.project,
        name=args.name,
        exist_ok=True,
        amp=True,
        patience=5,
    )
    split = "test" if Path(args.data, "test").is_dir() else "val"
    metrics = model.val(data=args.data, split=split, imgsz=args.imgsz, device=args.device)
    payload = {
        "model": args.model,
        "data": args.data,
        "split": split,
        "top1": float(getattr(metrics, "top1", 0.0)),
        "top5": float(getattr(metrics, "top5", 0.0)),
        "classes": int(getattr(metrics, "nc", 0) or 0),
    }
    out = Path(args.metrics_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"weights: {Path(args.project) / args.name / 'weights' / 'best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

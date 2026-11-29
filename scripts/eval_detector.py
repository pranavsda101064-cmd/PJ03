"""Evaluate a trained PJ03 detector and print per class metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from common.config import load_training


def per_class_rows(metrics: Any) -> list[dict[str, Any]]:
    """Return per class metric rows from an Ultralytics metrics object."""
    summary = getattr(metrics, "summary", None)
    if callable(summary):
        try:
            return list(summary())
        except Exception:
            pass
    rows: list[dict[str, Any]] = []
    names = getattr(metrics, "names", {}) or {}
    box = getattr(metrics, "box", None)
    if box is None:
        return rows
    indices = list(getattr(box, "ap_class_index", []) or [])
    precision = list(getattr(box, "p", []) or [])
    recall = list(getattr(box, "r", []) or [])
    ap50 = list(getattr(box, "ap50", []) or [])
    ap = list(getattr(box, "ap", []) or [])
    for position, class_id in enumerate(indices):
        class_id = int(class_id)
        name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
        rows.append(
            {
                "Class": name,
                "P": float(precision[position]) if position < len(precision) else 0.0,
                "R": float(recall[position]) if position < len(recall) else 0.0,
                "mAP50": float(ap50[position]) if position < len(ap50) else 0.0,
                "mAP50-95": float(ap[position]) if position < len(ap) else 0.0,
            }
        )
    return rows


def confusion_matrix_path(metrics: Any, output: str | Path | None = None) -> str | None:
    """Return the path to the confusion matrix image, plotting it if needed."""
    matrix = getattr(metrics, "confusion_matrix", None)
    save_dir = getattr(metrics, "save_dir", None)
    directory = Path(output) if output is not None else (Path(save_dir) if save_dir else None)
    if directory is not None:
        for name in ("confusion_matrix_normalized.png", "confusion_matrix.png"):
            candidate = directory / name
            if candidate.is_file():
                return str(candidate)
    if matrix is None or directory is None:
        return None
    captured: dict[str, str] = {}

    def on_plot(path: str | Path, _data: Any = None) -> None:
        captured["path"] = str(path)

    try:
        directory.mkdir(parents=True, exist_ok=True)
        matrix.plot(save_dir=str(directory), normalize=True, on_plot=on_plot)
    except Exception:
        return None
    return captured.get("path")


def evaluate(
    weights: str,
    data: str | Path,
    imgsz: int = 640,
    device: Any = "auto",
    conf: float = 0.001,
    output: str | Path | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Run validation and return per class metrics plus artifact paths."""
    from ultralytics import YOLO

    model = YOLO(weights)
    options: dict[str, Any] = {
        "data": str(data),
        "imgsz": imgsz,
        "conf": conf,
        "plots": True,
        "verbose": False,
        "split": split,
    }
    if device not in (None, "", "auto"):
        options["device"] = device
    metrics = model.val(**options)
    box = getattr(metrics, "box", None)
    return {
        "weights": weights,
        "data": str(data),
        "split": split,
        "rows": per_class_rows(metrics),
        "map50": float(getattr(box, "map50", 0.0) or 0.0) if box is not None else None,
        "map50_95": float(getattr(box, "map", 0.0) or 0.0) if box is not None else None,
        "confusion_matrix": confusion_matrix_path(metrics, output),
        "metrics": metrics,
    }


def print_report(result: dict[str, Any]) -> None:
    """Print a compact per class report."""
    print(f"weights: {result['weights']}")
    print(f"data: {result['data']}")
    rows = result["rows"]
    if not rows:
        print("no per class metrics were produced")
    else:
        print(f"{'class':<20} {'P':>7} {'R':>7} {'mAP50':>8} {'mAP50-95':>10}")
        for row in rows:
            print(
                f"{str(row.get('Class', '')):<20} "
                f"{float(row.get('P', row.get('Box-P', 0.0))):>7.3f} "
                f"{float(row.get('R', row.get('Box-R', 0.0))):>7.3f} "
                f"{float(row.get('mAP50', 0.0)):>8.3f} "
                f"{float(row.get('mAP50-95', 0.0)):>10.3f}"
            )
    print(f"confusion matrix: {result['confusion_matrix'] or 'not produced'}")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Evaluate a trained YOLO detector")
    parser.add_argument("--weights", required=True, help="trained weights such as runs/detect/humans_animals/weights/best.pt")
    parser.add_argument("--data", help="data.yaml path, defaults to configs/training.yaml dataset yaml")
    parser.add_argument("--imgsz", type=int, help="validation image size")
    parser.add_argument("--device", default="auto", help="cpu, 0, or auto")
    parser.add_argument("--conf", type=float, default=0.001, help="confidence floor for validation")
    parser.add_argument("--output", help="directory for plots, defaults to the Ultralytics run directory")
    parser.add_argument("--split", default="val", help="dataset split: val, test, or train")
    parser.add_argument("--json-out", help="optional path to write measured metrics as JSON")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    cfg = load_training()
    data = args.data or cfg.dataset.yaml
    imgsz = args.imgsz or cfg.detector.imgsz
    result = evaluate(
        weights=args.weights,
        data=data,
        imgsz=imgsz,
        device=args.device,
        conf=args.conf,
        output=args.output,
        split=args.split,
    )
    print_report(result)
    if args.json_out:
        import json

        payload = {
            "weights": result["weights"],
            "data": result["data"],
            "split": result["split"],
            "mAP50": result["map50"],
            "mAP50-95": result["map50_95"],
            "per_class": result["rows"],
            "confusion_matrix": result["confusion_matrix"],
        }
        from pathlib import Path as _Path

        target = _Path(args.json_out)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"json: {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

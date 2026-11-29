"""Fine tune a YOLO detector on a prepared PJ03 dataset.

The script loads configs/training.yaml, validates it, trains with Ultralytics,
runs validation, and optionally exports ONNX. Use --dry-run to validate the
configuration, paths, and classes without starting a training run.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from common.config import TrainingConfig, load_training


@dataclass
class TrainingPlan:
    """Validated training configuration and any validation messages."""

    data_yaml: Path
    classes: list[str]
    base_weights: str
    imgsz: int
    epochs: int
    batch: int
    device: Any
    project: str
    name: str
    export_onnx: bool
    export_imgsz: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        """Return True when no blocking errors were found."""
        return not self.errors


def build_plan(cfg: TrainingConfig) -> TrainingPlan:
    """Validate a training config and build a plan without touching the GPU."""
    dataset = cfg.dataset
    detector = cfg.detector
    plan = TrainingPlan(
        data_yaml=Path(dataset.yaml),
        classes=list(dataset.classes),
        base_weights=detector.base_weights,
        imgsz=detector.imgsz,
        epochs=detector.epochs,
        batch=detector.batch,
        device=detector.device,
        project=detector.project,
        name=detector.name,
        export_onnx=detector.export_onnx,
        export_imgsz=detector.export_imgsz,
    )
    if not plan.classes:
        plan.errors.append("dataset.classes is empty")
    if len(set(plan.classes)) != len(plan.classes):
        plan.errors.append("dataset.classes contains duplicates")
    if not plan.base_weights:
        plan.errors.append("detector.base_weights is empty")
    if plan.imgsz <= 0:
        plan.errors.append("detector.imgsz must be positive")
    if plan.epochs <= 0:
        plan.errors.append("detector.epochs must be positive")
    if plan.batch == 0:
        plan.errors.append("detector.batch must not be zero")
    if detector.workers < 0:
        plan.errors.append("detector.workers must not be negative")
    if detector.freeze < 0:
        plan.errors.append("detector.freeze must not be negative")
    if plan.export_imgsz <= 0:
        plan.errors.append("detector.export_imgsz must be positive")
    fractions = dataset.val_fraction + dataset.test_fraction
    if not 0.0 <= dataset.val_fraction < 1.0:
        plan.errors.append("dataset.val_fraction must be in [0, 1)")
    if not 0.0 <= dataset.test_fraction < 1.0:
        plan.errors.append("dataset.test_fraction must be in [0, 1)")
    if fractions >= 1.0:
        plan.errors.append("dataset.val_fraction plus test_fraction must be below 1")
    if not plan.data_yaml.is_file():
        plan.warnings.append(f"dataset yaml not found yet: {plan.data_yaml}")
    output_name = plan.name if plan.name else "train"
    plan.warnings.append(f"weights and exports will be written under {plan.project}/{output_name}")
    return plan


def dry_run(cfg: TrainingConfig) -> int:
    """Print the validation plan and return a process exit code."""
    plan = build_plan(cfg)
    print("training plan")
    print(f"  data: {plan.data_yaml}")
    print(f"  classes: {len(plan.classes)} ({', '.join(plan.classes[:8])}{' ...' if len(plan.classes) > 8 else ''})")
    print(f"  base weights: {plan.base_weights}")
    print(f"  imgsz: {plan.imgsz} epochs: {plan.epochs} batch: {plan.batch} device: {plan.device}")
    print(f"  output: {plan.project}/{plan.name}")
    print(f"  export onnx: {plan.export_onnx} imgsz: {plan.export_imgsz}")
    for warning in plan.warnings:
        print(f"warning: {warning}")
    for error in plan.errors:
        print(f"error: {error}")
    print("config valid" if plan.ok else "config invalid")
    return 0 if plan.ok else 1


def train(cfg: TrainingConfig, plan: TrainingPlan | None = None) -> dict[str, Any]:
    """Train, validate, and optionally export the detector. Returns artifact paths."""
    plan = plan or build_plan(cfg)
    if not plan.ok:
        raise ValueError("training config is invalid: " + "; ".join(plan.errors))
    if not plan.data_yaml.is_file():
        raise FileNotFoundError(f"dataset yaml not found: {plan.data_yaml}")

    from ultralytics import YOLO

    detector = cfg.detector
    model = YOLO(plan.base_weights)
    model.train(
        data=str(plan.data_yaml),
        imgsz=plan.imgsz,
        epochs=plan.epochs,
        batch=plan.batch,
        device=plan.device,
        freeze=detector.freeze,
        patience=detector.patience,
        workers=detector.workers,
        amp=detector.amp,
        project=plan.project,
        name=plan.name,
        exist_ok=True,
    )
    trainer = getattr(model, "trainer", None)
    best = Path(getattr(trainer, "best", "") or "") if trainer is not None else Path("")
    run_dir = Path(getattr(trainer, "save_dir", "") or Path(plan.project) / plan.name)
    metrics = model.val(data=str(plan.data_yaml), imgsz=plan.imgsz, device=plan.device, split="val")
    result: dict[str, Any] = {
        "best": str(best),
        "last": str(Path(getattr(trainer, "last", "") or "")),
        "run_dir": str(run_dir),
        "metrics": metrics,
        "onnx": None,
    }
    if plan.export_onnx:
        result["onnx"] = str(model.export(format="onnx", imgsz=plan.export_imgsz))
    return result


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Train a YOLO detector for PJ03")
    parser.add_argument("--config", default="configs/training.yaml", help="training config path")
    parser.add_argument("--dry-run", action="store_true", help="validate config and paths only")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    cfg = load_training(args.config)
    if args.dry_run:
        return dry_run(cfg)
    result = train(cfg)
    print(f"best weights: {result['best']}")
    print(f"run directory: {result['run_dir']}")
    if result["onnx"]:
        print(f"onnx export: {result['onnx']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Resume an interrupted Ultralytics detector training run."""

from __future__ import annotations

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    """Resume training from a last.pt checkpoint."""
    parser = argparse.ArgumentParser(description="Resume detector training")
    parser.add_argument("--weights", required=True, help="last.pt checkpoint from the interrupted run")
    args = parser.parse_args(argv)
    from ultralytics import YOLO

    model = YOLO(args.weights)
    model.train(resume=True)
    trainer = getattr(model, "trainer", None)
    if trainer is not None:
        print(f"best: {Path(trainer.best)}")
        print(f"last: {Path(trainer.last)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

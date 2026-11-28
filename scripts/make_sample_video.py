"""Generate a looping sample camera video for laptop-only demos."""

from __future__ import annotations

from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "tests" / "data" / "messi5.jpg"
TARGET = ROOT / "data" / "evidence" / "laptop_camera.mp4"


def fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def main() -> int:
    image = cv2.imread(str(SOURCE))
    if image is None:
        raise SystemExit(f"cannot read {SOURCE}")
    height, width = image.shape[:2]
    crop_w = min(width, 500)
    crop_h = min(height, 320)
    x = max((width - crop_w) // 2, 0)
    y = max((height - crop_h) // 2, 0)
    frame = image[y : y + crop_h, x : x + crop_w]
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(TARGET), fourcc("mp4v"), 15.0, (crop_w, crop_h))
    if not writer.isOpened():
        raise SystemExit("cannot open video writer")
    frames = 300
    for _ in range(frames):
        writer.write(frame)
    writer.release()
    print(f"wrote {TARGET} ({frames} frames, {crop_w}x{crop_h})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

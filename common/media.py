"""Shared helpers for saving uploaded media and preparing it for playback."""

from __future__ import annotations

import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
UPLOADS = ROOT / "data" / "uploads"
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
MAX_UPLOAD_BYTES = 512 * 1024 * 1024


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def save_upload(name: str, data: bytes, directory: str | Path = UPLOADS) -> Path:
    """Save uploaded bytes under a safe unique name."""
    target_dir = Path(directory)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe = Path(name).name or "upload"
    path = target_dir / f"{int(time.time() * 1000)}_{safe}"
    path.write_bytes(data)
    return path


def image_to_video(path: str | Path, seconds: int = 20, fps: int = 15, max_side: int = 1280) -> Path:
    """Turn a still image into a short looping video the camera can read."""
    source = Path(path)
    image = cv2.imread(str(source))
    if image is None:
        raise ValueError("cannot read uploaded image")
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    elif image.shape[2] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    height, width = image.shape[:2]
    longest = max(height, width)
    if longest > max_side:
        scale = max_side / longest
        image = cv2.resize(image, (max(1, int(width * scale)), max(1, int(height * scale))))
    output = source.with_suffix(".mp4")
    writer = cv2.VideoWriter(str(output), _fourcc("mp4v"), float(fps), (image.shape[1], image.shape[0]))
    if not writer.isOpened():
        raise ValueError("cannot create video from image")
    for _ in range(max(1, int(seconds * fps))):
        writer.write(image)
    writer.release()
    return output


def prepare_media(name: str, data: bytes, directory: str | Path = UPLOADS) -> Path:
    """Save an upload and convert images to a short video."""
    path = save_upload(name, data, directory)
    if path.suffix.lower() in IMAGE_SUFFIXES:
        return image_to_video(path)
    return path

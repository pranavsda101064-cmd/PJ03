"""Enrol the admin face from a webcam or an image folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from common.config import load_perception
from perception.face import AdminFaceMatcher, save_embeddings

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def collect_from_folder(matcher: AdminFaceMatcher, folder: str | Path, max_photos: int) -> list[np.ndarray]:
    """Collect embeddings for images in a folder."""
    features: list[np.ndarray] = []
    for path in sorted(Path(folder).iterdir()):
        if len(features) >= max_photos:
            break
        if path.suffix.lower() not in IMAGE_EXT:
            continue
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path.name}: unreadable")
            continue
        feature = matcher.enroll(image)
        if feature is None:
            print(f"{path.name}: no face")
            continue
        features.append(feature.reshape(-1))
        print(f"{path.name}: ok")
    return features


def collect_from_webcam(matcher: AdminFaceMatcher, index: int, max_photos: int) -> list[np.ndarray]:
    """Collect embeddings from a live webcam, pressing c to capture."""
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        raise SystemExit("cannot open webcam")
    features: list[np.ndarray] = []
    print("press c to capture, q to quit")
    try:
        while len(features) < max_photos:
            ok, frame = capture.read()
            if not ok:
                break
            cv2.imshow("enrol admin", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                feature = matcher.enroll(frame)
                if feature is None:
                    print("no face")
                else:
                    features.append(feature.reshape(-1))
                    print(f"captured {len(features)}")
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return features


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for admin enrolment."""
    parser = argparse.ArgumentParser(description="Enrol the admin face")
    parser.add_argument("--source", choices=["webcam", "folder"], default="folder")
    parser.add_argument("--path", default="data/admin_faces")
    parser.add_argument("--out", default="data/admin_faces/embeddings.npz")
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--max-photos", type=int, default=20)
    args = parser.parse_args(argv)

    cfg = load_perception().face
    matcher = AdminFaceMatcher(cfg, embeddings_path=args.out)
    if args.source == "folder":
        features = collect_from_folder(matcher, args.path, args.max_photos)
    else:
        features = collect_from_webcam(matcher, args.camera_index, args.max_photos)
    if not features:
        print("no faces collected")
        return 1
    embeddings = np.vstack(features)
    save_embeddings(args.out, embeddings)
    print(f"saved {len(embeddings)} embeddings to {args.out}")
    if len(embeddings) < 10:
        print("warning: fewer than 10 embeddings, recognition may be unstable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

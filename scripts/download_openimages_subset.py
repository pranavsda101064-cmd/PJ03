"""Download a class-filtered Open Images subset and merge it into a YOLO dataset."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import requests

CLASS_IDS = {
    "/m/01dws": (8, "bear"),
    "/m/01g317": (0, "person"),
    "/m/01xq0k1": (2, "cow"),
    "/m/01yrx": (7, "cat"),
    "/m/03bk1": (10, "giraffe"),
    "/m/03k3r": (11, "horse"),
    "/m/07bgp": (12, "sheep"),
    "/m/07dm6": (3, "tiger"),
    "/m/0898b": (9, "zebra"),
    "/m/096mb": (4, "lion"),
    "/m/09kx5": (5, "deer"),
    "/m/0bt9lr": (6, "dog"),
    "/m/0bwd_0j": (1, "elephant"),
}


def _row_map(path: Path) -> dict[str, tuple[int, str]]:
    del path
    return dict(CLASS_IDS)


def select_images(
    csv_path: Path,
    max_per_class: int,
    split: str,
) -> tuple[dict[str, list[tuple[int, float, float, float, float]]], Counter[str]]:
    """Select image ids and normalized boxes for the configured classes."""
    selected: dict[str, list[tuple[int, float, float, float, float]]] = {}
    image_classes: dict[str, set[str]] = {}
    counts: Counter[str] = Counter()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 8:
                continue
            image_id, _source, label = row[0], row[1], row[2]
            target = CLASS_IDS.get(label)
            if target is None:
                continue
            class_id, name = target
            seen = image_classes.get(image_id)
            if seen is None:
                if counts[name] >= max_per_class:
                    continue
                seen = set()
                image_classes[image_id] = seen
                counts[name] += 1
            elif name not in seen and counts[name] >= max_per_class:
                continue
            elif name not in seen:
                counts[name] += 1
            seen.add(name)
            try:
                xmin, xmax, ymin, ymax = (float(row[i]) for i in (4, 5, 6, 7))
            except ValueError:
                continue
            width = xmax - xmin
            height = ymax - ymin
            if width <= 0 or height <= 0:
                continue
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            selected.setdefault(image_id, []).append((class_id, cx, cy, width, height))
    return selected, counts


def download_one(image_id: str, split: str, images_dir: Path) -> tuple[str, str | None]:
    """Download one Open Images JPEG from the official CVDF mirror."""
    target = images_dir / f"oi_{image_id}.jpg"
    if target.is_file() and target.stat().st_size > 0:
        return image_id, None
    url = f"https://s3.amazonaws.com/open-images-dataset/{split}/{image_id}.jpg"
    try:
        response = requests.get(url, timeout=60, verify=False)
        if response.status_code != 200 or not response.content:
            return image_id, f"http {response.status_code}"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(response.content)
        return image_id, None
    except Exception as exc:
        return image_id, str(exc)


def write_label(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    """Write one YOLO label file."""
    lines = [f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for c, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def merge_subset(
    selected: dict[str, list[tuple[int, float, float, float, float]]],
    split: str,
    source_dir: Path,
    detector_root: Path,
) -> int:
    """Copy downloaded images and labels into the detector dataset."""
    image_target_dir = detector_root / "images" / split
    label_target_dir = detector_root / "labels" / split
    image_target_dir.mkdir(parents=True, exist_ok=True)
    label_target_dir.mkdir(parents=True, exist_ok=True)
    merged = 0
    for image_id, boxes in selected.items():
        source = source_dir / f"oi_{image_id}.jpg"
        if not source.is_file():
            continue
        name = f"oi_{image_id}.jpg"
        shutil.copy2(source, image_target_dir / name)
        write_label(label_target_dir / f"oi_{image_id}.txt", boxes)
        merged += 1
    return merged


def main(argv: list[str] | None = None) -> int:
    """Download and merge Open Images train and validation subsets."""
    parser = argparse.ArgumentParser(description="Download a filtered Open Images subset")
    parser.add_argument("--train-csv", default="data/datasets/openimages/meta/oidv6-train-annotations-bbox.csv")
    parser.add_argument("--val-csv", default="data/datasets/openimages/meta/validation-annotations-bbox.csv")
    parser.add_argument("--output", default="data/datasets/openimages")
    parser.add_argument("--detector-root", default="data/datasets/detector_coco")
    parser.add_argument("--train-per-class", type=int, default=500)
    parser.add_argument("--val-per-class", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args(argv)

    output = Path(args.output)
    detector_root = Path(args.detector_root)
    train_selected, train_counts = select_images(Path(args.train_csv), args.train_per_class, "train")
    val_selected, val_counts = select_images(Path(args.val_csv), args.val_per_class, "validation")
    result: dict[str, Any] = {
        "train_class_images": dict(train_counts),
        "val_class_images": dict(val_counts),
        "train_images_selected": len(train_selected),
        "val_images_selected": len(val_selected),
    }

    for split, selected in (("train", train_selected), ("validation", val_selected)):
        source_dir = output / "images" / split
        source_dir.mkdir(parents=True, exist_ok=True)
        failures: list[tuple[str, str]] = []
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(download_one, image_id, split, source_dir) for image_id in selected]
            for future in as_completed(futures):
                image_id, error = future.result()
                if error:
                    failures.append((image_id, error))
        target_split = "val" if split == "validation" else "train"
        merged = merge_subset(selected, target_split, source_dir, detector_root)
        result[f"{split}_downloaded"] = merged
        result[f"{split}_failures"] = len(failures)
        result[f"{split}_failure_examples"] = failures[:5]

    manifest = output / "manifest.json"
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"manifest: {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Download a focused COCO subset for Elephant Crossing training.

The script reads public COCO annotations, selects images containing railway and
elephant related classes, downloads only those images, and writes a manifest.
No credentials are required. Runtime code never calls this script.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx

ANNOTATION_URL = "https://images.cocodataset.org/annotations/annotations_trainval2017.zip"
IMAGE_BASE = "https://images.cocodataset.org/{split}/{name}"
DEFAULT_CLASSES = {
    "elephant": 21,
    "train": 7,
    "person": 1,
    "cow": 20,
    "bus": 6,
    "truck": 8,
}


def _download_file(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    command = ["curl.exe", "-L", "-k", "--fail", "--retry", "3", "-o", str(dest), url]
    result = subprocess.run(command, capture_output=True, text=True, timeout=1800)
    if result.returncode != 0:
        raise RuntimeError((result.stderr or "download failed")[-500:])
    return dest


def _load_annotations(raw_dir: Path) -> dict[str, dict[str, Any]]:
    archive = raw_dir / "annotations_trainval2017.zip"
    _download_file(ANNOTATION_URL, archive)
    output: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(archive) as bundle:
        for split in ("train", "val"):
            name = f"annotations/instances_{split}2017.json"
            with bundle.open(name) as handle:
                output[split] = json.load(handle)
    return output


def _select(annotations: dict[str, Any], wanted: dict[str, int], per_class: int) -> dict[str, set[int]]:
    categories = {int(item["id"]): str(item["name"]) for item in annotations.get("categories", [])}
    by_class: dict[str, set[int]] = {name: set() for name in wanted}
    for record in annotations.get("annotations", []):
        category = categories.get(int(record.get("category_id", -1)), "")
        for name, class_id in wanted.items():
            if int(record.get("category_id", -1)) == class_id and len(by_class[name]) < per_class:
                by_class[name].add(int(record["image_id"]))
    return by_class


def _download_image(split: str, image_id: int, images_dir: Path) -> Path | None:
    name = f"{image_id:012d}.jpg"
    dest = images_dir / split / name
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    url = IMAGE_BASE.format(split=f"{split}2017", name=name)
    try:
        with httpx.Client(timeout=30.0, verify=False, follow_redirects=True) as client:
            response = client.get(url)
        if response.status_code == 200 and len(response.content) > 1000:
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(response.content)
            return dest
    except Exception:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download a focused COCO elephant/railway subset")
    parser.add_argument("--raw-dir", default="data/datasets/raw")
    parser.add_argument("--images-dir", default="data/datasets/elephant_crossing/images")
    parser.add_argument("--manifest", default="data/datasets/elephant_crossing/download_manifest.json")
    parser.add_argument("--per-class", type=int, default=700)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--splits", default="train,val")
    args = parser.parse_args(argv)
    raw_dir = Path(args.raw_dir)
    images_dir = Path(args.images_dir)
    splits = [item.strip() for item in args.splits.split(",") if item.strip()]
    annotations = _load_annotations(raw_dir)
    manifest: dict[str, Any] = {"source": ANNOTATION_URL, "classes": DEFAULT_CLASSES, "splits": {}}
    for split in splits:
        if split not in annotations:
            continue
        selected = _select(annotations[split], DEFAULT_CLASSES, args.per_class)
        image_ids = sorted(set().union(*selected.values())) if selected else []
        manifest["splits"][split] = {"per_class": {k: len(v) for k, v in selected.items()}, "images": len(image_ids)}
        downloaded = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_download_image, split, image_id, images_dir) for image_id in image_ids]
            for future in as_completed(futures):
                if future.result() is not None:
                    downloaded += 1
        manifest["splits"][split]["downloaded"] = downloaded
        print(f"{split}: selected {len(image_ids)} images, downloaded {downloaded}")
    dest = Path(args.manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"manifest: {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

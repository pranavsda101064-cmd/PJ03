"""Merge the Ultralytics African Wildlife dataset into Elephant Crossing."""

from __future__ import annotations

import argparse
import shutil
import zipfile
from pathlib import Path

SOURCE_CLASSES = {0: 4, 1: 0, 2: 5, 3: 6}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge African Wildlife YOLO data")
    parser.add_argument("--archive", default="data/datasets/raw/african-wildlife.zip")
    parser.add_argument("--dataset", default="data/datasets/elephant_crossing")
    args = parser.parse_args(argv)
    root = Path(args.dataset)
    with zipfile.ZipFile(args.archive) as bundle:
        bundle.extractall(Path(args.archive).parent / "african-wildlife")
    source = Path(args.archive).parent / "african-wildlife"
    copied = 0
    for split in ("train", "val", "test"):
        src_images = source / "images" / split
        src_labels = source / "labels" / split
        if not src_images.is_dir():
            continue
        dst_images = root / "images" / split
        dst_labels = root / "labels" / split
        dst_images.mkdir(parents=True, exist_ok=True)
        dst_labels.mkdir(parents=True, exist_ok=True)
        for image in sorted(src_images.iterdir()):
            if image.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            name = f"aw_{image.name}"
            label_src = src_labels / (image.stem + ".txt")
            if not label_src.is_file():
                continue
            shutil.copy2(image, dst_images / name)
            rows: list[str] = []
            for line in label_src.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) < 5:
                    continue
                class_id = SOURCE_CLASSES.get(int(parts[0]))
                if class_id is None:
                    continue
                rows.append(" ".join([str(class_id), *parts[1:5]]))
            (dst_labels / (Path(name).stem + ".txt")).write_text("\n".join(rows) + ("\n" if rows else ""), encoding="utf-8")
            copied += 1
    print(f"merged images={copied}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

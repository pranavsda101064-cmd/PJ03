"""Build one COCO annotation file from the downloaded Elephant Crossing subset."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path
from typing import Any

CLASSES = {"elephant": 21, "train": 7, "person": 1, "cow": 20, "bus": 6, "truck": 8}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge COCO subset annotations")
    parser.add_argument("--archive", default="data/datasets/raw/annotations_trainval2017.zip")
    parser.add_argument("--output", default="data/datasets/elephant_crossing/annotations.json")
    parser.add_argument("--per-class", type=int, default=700)
    args = parser.parse_args(argv)
    images: list[dict[str, Any]] = []
    annotations: list[dict[str, Any]] = []
    categories: list[dict[str, Any]] = []
    with zipfile.ZipFile(args.archive) as bundle:
        data = json.load(bundle.open("annotations/instances_train2017.json"))
        categories = data.get("categories", [])
        for split in ("train", "val"):
            part = data if split == "train" else json.load(bundle.open("annotations/instances_val2017.json"))
            by_class: dict[str, set[int]] = {name: set() for name in CLASSES}
            image_map = {int(item["id"]): item for item in part.get("images", [])}
            for record in part.get("annotations", []):
                category_id = int(record.get("category_id", -1))
                for name, class_id in CLASSES.items():
                    if category_id == class_id and len(by_class[name]) < args.per_class:
                        by_class[name].add(int(record["image_id"]))
            selected = set().union(*by_class.values())
            for image_id in selected:
                item = dict(image_map[image_id])
                item["file_name"] = f"{split}/{item['file_name']}"
                images.append(item)
            for record in part.get("annotations", []):
                if int(record["image_id"]) in selected:
                    annotations.append(dict(record))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({"images": images, "annotations": annotations, "categories": categories}),
        encoding="utf-8",
    )
    print(f"images={len(images)} annotations={len(annotations)} output={output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

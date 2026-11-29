"""Convert public detection datasets into YOLO format for PJ03 training.

This script never downloads data. It reads local COCO detection JSON or an
Open Images style CSV and writes images plus normalized YOLO labels into
images/{train,val,test} and labels/{train,val,test}, along with data.yaml.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from common.config import TrainingConfig, load_training

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASS_ALIASES = {
    "human": "person",
    "people": "person",
    "person": "person",
    "man": "person",
    "woman": "person",
    "cattle": "cow",
    "calf": "cow",
}
OPEN_IMAGES_IGNORED_COLUMN = "confidence"


@dataclass
class ImageRecord:
    """One image with its YOLO boxes and where the source image lives."""

    name: str
    source: Path
    boxes: list[tuple[int, float, float, float, float]] = field(default_factory=list)


@dataclass
class PrepareSummary:
    """Counts returned by a prepare run."""

    output: Path
    data_yaml: Path
    classes: list[str]
    split_counts: dict[str, int]
    image_count: int
    box_count: int
    skipped_labels: dict[str, int]
    missing_images: list[str]
    dry_run: bool


def normalize_label(name: str) -> str:
    """Normalize a class name for case and separator tolerant matching."""
    cleaned = str(name).strip().lower().replace("_", " ").replace("-", " ")
    cleaned = " ".join(cleaned.split())
    return CLASS_ALIASES.get(cleaned, cleaned)


def build_class_map(classes: list[str]) -> dict[str, int]:
    """Map normalized class names to contiguous YOLO class ids."""
    mapping: dict[str, int] = {}
    for index, name in enumerate(classes):
        mapping[normalize_label(name)] = index
    return mapping


def resolve_class(name: str, class_map: dict[str, int]) -> int | None:
    """Return the configured class id for a label, or None when unknown."""
    return class_map.get(normalize_label(name))


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    """Clamp one coordinate into the normalized range."""
    return max(low, min(high, value))


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, width: float, height: float) -> tuple[float, float, float, float]:
    """Convert absolute xyxy pixels into normalized center, width, height."""
    if width <= 0 or height <= 0:
        return (0.0, 0.0, 0.0, 0.0)
    box_w = clamp((x2 - x1) / width)
    box_h = clamp((y2 - y1) / height)
    cx = clamp(((x1 + x2) / 2.0) / width)
    cy = clamp(((y1 + y2) / 2.0) / height)
    return (cx, cy, box_w, box_h)


def xywh_to_yolo(x: float, y: float, box_w: float, box_h: float, width: float, height: float) -> tuple[float, float, float, float]:
    """Convert absolute COCO xywh pixels into normalized YOLO values."""
    return xyxy_to_yolo(x, y, x + box_w, y + box_h, width, height)


def format_yolo_line(class_id: int, box: tuple[float, float, float, float]) -> str:
    """Format one YOLO label row."""
    cx, cy, box_w, box_h = box
    return f"{int(class_id)} {cx:.6f} {cy:.6f} {box_w:.6f} {box_h:.6f}"


def write_label_file(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    """Write one label file with a trailing newline on every row."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [format_yolo_line(box[0], (box[1], box[2], box[3], box[4])) for box in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def load_class_descriptions(csv_path: Path) -> dict[str, str]:
    """Load an Open Images class-descriptions-boxable.csv next to the annotations."""
    candidate = csv_path.parent / "class-descriptions-boxable.csv"
    if not candidate.is_file():
        return {}
    descriptions: dict[str, str] = {}
    with candidate.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            if len(row) < 2:
                continue
            descriptions[row[0].strip()] = row[1].strip()
    return descriptions


def coco_records(
    coco_json: str | Path,
    images_dir: str | Path,
    class_map: dict[str, int],
) -> tuple[list[ImageRecord], Counter[str]]:
    """Read a COCO detection annotation file and build YOLO image records."""
    data = json.loads(Path(coco_json).read_text(encoding="utf-8"))
    images = {int(item["id"]): item for item in data.get("images", [])}
    categories = {int(item["id"]): str(item.get("name", "")) for item in data.get("categories", [])}
    grouped: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    for annotation in data.get("annotations", []):
        category = categories.get(int(annotation.get("category_id", -1)), "")
        class_id = resolve_class(category, class_map)
        if class_id is None:
            skipped[category] += 1
            continue
        image = images.get(int(annotation.get("image_id", -1)))
        if image is None:
            continue
        width = float(image.get("width") or 0)
        height = float(image.get("height") or 0)
        bbox = annotation.get("bbox") or []
        if len(bbox) < 4 or width <= 0 or height <= 0:
            continue
        x, y, box_w, box_h = (float(value) for value in bbox[:4])
        if box_w <= 0 or box_h <= 0:
            continue
        norm = xywh_to_yolo(x, y, box_w, box_h, width, height)
        grouped[int(image["id"])].append((class_id, norm[0], norm[1], norm[2], norm[3]))
    records: list[ImageRecord] = []
    root = Path(images_dir)
    for image_id, boxes in grouped.items():
        image = images[image_id]
        name = str(image.get("file_name", "")).strip()
        if not name or not boxes:
            continue
        records.append(ImageRecord(name=name, source=root / name, boxes=boxes))
    return records, skipped


def _first_present(row: dict[str, str], keys: tuple[str, ...]) -> str | None:
    """Return the first non empty value among candidate lower case column keys."""
    for key in keys:
        value = row.get(key)
        if value not in (None, ""):
            return str(value).strip()
    return None


def _find_image(images_dir: Path, image_id: str) -> Path | None:
    """Find an Open Images file by id across common image extensions."""
    direct = images_dir / image_id
    if direct.is_file():
        return direct
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{image_id}{extension}"
        if candidate.is_file():
            return candidate
    for candidate in images_dir.glob(f"{image_id}.*"):
        if candidate.suffix.lower() in IMAGE_EXTENSIONS:
            return candidate
    return None


def openimages_records(
    csv_path: str | Path,
    images_dir: str | Path,
    class_map: dict[str, int],
) -> tuple[list[ImageRecord], Counter[str]]:
    """Best effort reader for Open Images style box CSV annotations."""
    csv_path = Path(csv_path)
    descriptions = load_class_descriptions(csv_path)
    root = Path(images_dir)
    grouped: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    sources: dict[str, Path] = {}
    skipped: Counter[str] = Counter()
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            return [], skipped
        lookup = {name.strip().lower(): name for name in reader.fieldnames}
        for raw in reader:
            row = {key.strip().lower(): value for key, value in raw.items() if key is not None}
            image_id = _first_present(row, ("imageid", "image_id", "image id", "filename", "file_name"))
            label = _first_present(row, ("labelname", "label", "class", "classname", "displayname", "category"))
            if not image_id or not label:
                continue
            display = descriptions.get(label, label)
            class_id = resolve_class(display, class_map)
            if class_id is None:
                skipped[display] += 1
                continue
            try:
                xmin = float(row.get("xmin", ""))
                xmax = float(row.get("xmax", ""))
                ymin = float(row.get("ymin", ""))
                ymax = float(row.get("ymax", ""))
            except ValueError:
                continue
            if xmax <= xmin or ymax <= ymin:
                continue
            box_w = clamp(xmax - xmin)
            box_h = clamp(ymax - ymin)
            cx = clamp((xmin + xmax) / 2.0)
            cy = clamp((ymin + ymax) / 2.0)
            grouped[image_id].append((class_id, cx, cy, box_w, box_h))
            if image_id not in sources:
                found = _find_image(root, image_id)
                sources[image_id] = found if found is not None else root / image_id
    records: list[ImageRecord] = []
    for image_id, boxes in grouped.items():
        if not boxes:
            continue
        source = sources.get(image_id) or root / image_id
        records.append(ImageRecord(name=source.name, source=source, boxes=boxes))
    return records, skipped


def split_records(
    records: list[ImageRecord],
    val_fraction: float,
    test_fraction: float,
    seed: int = 42,
) -> dict[str, list[ImageRecord]]:
    """Deterministically split records into train, val, and test buckets."""
    ordered = list(records)
    random.Random(seed).shuffle(ordered)
    total = len(ordered)
    test_count = int(total * max(0.0, test_fraction))
    val_count = int(total * max(0.0, val_fraction))
    if test_count + val_count > total:
        test_count = min(test_count, total)
        val_count = max(0, total - test_count)
    train_end = total - val_count - test_count
    return {
        "train": ordered[:train_end],
        "val": ordered[train_end : train_end + val_count],
        "test": ordered[train_end + val_count :],
    }


def _unique_name(name: str, used: set[str]) -> str:
    """Return a file name that is unique within one split."""
    if name not in used:
        used.add(name)
        return name
    stem = Path(name).stem
    suffix = Path(name).suffix
    index = 1
    while f"{stem}_{index}{suffix}" in used:
        index += 1
    candidate = f"{stem}_{index}{suffix}"
    used.add(candidate)
    return candidate


def write_dataset(
    splits: dict[str, list[ImageRecord]],
    output: str | Path,
    classes: list[str],
    dry_run: bool = False,
) -> PrepareSummary:
    """Write split images, labels, and data.yaml to the output directory."""
    root = Path(output)
    split_counts: dict[str, int] = {}
    image_count = 0
    box_count = 0
    missing: list[str] = []
    for split, records in splits.items():
        used: set[str] = set()
        split_counts[split] = len(records)
        for record in records:
            image_count += 1
            box_count += len(record.boxes)
            if not record.source.is_file():
                missing.append(str(record.source))
                continue
            name = _unique_name(record.name, used)
            if dry_run:
                continue
            image_target = root / "images" / split / name
            label_target = root / "labels" / split / f"{Path(name).stem}.txt"
            image_target.parent.mkdir(parents=True, exist_ok=True)
            label_target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(record.source, image_target)
            write_label_file(label_target, record.boxes)
    data_yaml = root / "data.yaml"
    if not dry_run:
        for split in splits:
            (root / "images" / split).mkdir(parents=True, exist_ok=True)
            (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {
            "path": str(root.resolve()).replace("\\", "/"),
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": {index: name for index, name in enumerate(classes)},
        }
        data_yaml.parent.mkdir(parents=True, exist_ok=True)
        data_yaml.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return PrepareSummary(
        output=root,
        data_yaml=data_yaml,
        classes=list(classes),
        split_counts=split_counts,
        image_count=image_count,
        box_count=box_count,
        skipped_labels={},
        missing_images=missing,
        dry_run=dry_run,
    )


def prepare_dataset(
    cfg: TrainingConfig,
    coco_json: str | Path | None = None,
    images: str | Path | None = None,
    openimages_csv: str | Path | None = None,
    output: str | Path | None = None,
    dry_run: bool = False,
) -> PrepareSummary:
    """Convert the supplied annotations into YOLO format and split them."""
    classes = list(cfg.dataset.classes)
    if not classes:
        raise ValueError("dataset.classes is empty in the training config")
    class_map = build_class_map(classes)
    records: list[ImageRecord] = []
    skipped: Counter[str] = Counter()
    if coco_json is not None:
        if images is None:
            raise ValueError("--images is required with --coco-json")
        coco, coco_skipped = coco_records(coco_json, images, class_map)
        records.extend(coco)
        skipped.update(coco_skipped)
    if openimages_csv is not None:
        if images is None:
            raise ValueError("--images is required with --openimages-csv")
        open_images, open_skipped = openimages_records(openimages_csv, images, class_map)
        records.extend(open_images)
        skipped.update(open_skipped)
    if not records:
        raise ValueError("no annotated images matched the configured classes")
    output_dir = Path(output) if output is not None else Path(cfg.dataset.yaml).parent
    splits = split_records(records, cfg.dataset.val_fraction, cfg.dataset.test_fraction)
    summary = write_dataset(splits, output_dir, classes, dry_run=dry_run)
    summary.skipped_labels = dict(skipped)
    return summary


def print_download_instructions(cfg: TrainingConfig) -> None:
    """Print manual download hints from the training config without networking."""
    sources = cfg.dataset.sources or {}
    print("Automatic download is disabled. Fetch data manually and rerun this script.")
    coco = sources.get("coco") or {}
    if coco.get("annotations"):
        print(f"COCO annotations: {coco['annotations']}")
    if coco.get("url"):
        print(f"COCO images: {coco['url']}/train2017.zip and val2017.zip")
    open_images = sources.get("open_images") or {}
    if open_images:
        print("Open Images V7: https://storage.googleapis.com/openimages/web/download_v7.html")
        print("Download the box annotations CSVs and the class descriptions CSV.")
    print("Suggested layout: data/raw/coco/train2017 and data/raw/openimages/train")


def build_parser() -> argparse.ArgumentParser:
    """Create the command line parser."""
    parser = argparse.ArgumentParser(description="Convert COCO or Open Images boxes to YOLO format")
    parser.add_argument("--config", default="configs/training.yaml", help="training config path")
    parser.add_argument("--coco-json", help="COCO instances annotation JSON")
    parser.add_argument("--images", help="image directory for the annotations")
    parser.add_argument("--openimages-csv", help="Open Images style box annotation CSV")
    parser.add_argument("--output", help="output dataset directory")
    parser.add_argument("--dry-run", action="store_true", help="validate and count without writing")
    parser.add_argument("--download", action="store_true", help="print manual download instructions and exit")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    args = build_parser().parse_args(argv)
    cfg = load_training(args.config)
    if args.download:
        print_download_instructions(cfg)
        return 0
    if not args.coco_json and not args.openimages_csv:
        print("nothing to do: pass --coco-json or --openimages-csv")
        return 2
    summary = prepare_dataset(
        cfg,
        coco_json=args.coco_json,
        images=args.images,
        openimages_csv=args.openimages_csv,
        output=args.output,
        dry_run=args.dry_run,
    )
    print(f"output: {summary.output}")
    print(f"data.yaml: {summary.data_yaml}")
    print(f"classes: {len(summary.classes)}")
    print(f"images: {summary.image_count} boxes: {summary.box_count}")
    for split, count in summary.split_counts.items():
        print(f"  {split}: {count}")
    if summary.skipped_labels:
        print("skipped labels:")
        for name, count in sorted(summary.skipped_labels.items()):
            print(f"  {name}: {count}")
    if summary.missing_images:
        print(f"missing image files: {len(summary.missing_images)}")
        for name in summary.missing_images[:5]:
            print(f"  {name}")
    if summary.dry_run:
        print("dry run: no files were written")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

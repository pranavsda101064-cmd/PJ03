"""Expand the elephant_crossing dataset with Indian/Asian elephants, trains, and forest negatives."""

from __future__ import annotations

import argparse
import csv
import shutil
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import urllib3
from ultralytics import YOLO

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Target dataset classes in data/datasets/elephant_crossing/data.yaml:
# 0: elephant, 1: train, 2: person, 3: cow, 4: buffalo, 5: rhino, 6: zebra
OI_TARGET_CLASSES = {
    "/m/0bwd_0j": 0,  # Elephant
    "/m/07jdr": 1,    # Train
    "/m/01g317": 2,   # Person
    "/m/01xq0k1": 3,  # Cattle -> cow
    "/m/03d443": 5,   # Rhinoceros -> rhino
    "/m/0898b": 6,    # Zebra -> zebra
}
OI_TREE_CLASSES = {"/m/07j7r", "/m/0cdl1"}  # Tree, Palm tree


def existing_oi_ids(root: Path) -> set[str]:
    """Return OpenImages IDs already present in elephant_crossing."""
    ids: set[str] = set()
    for split in ("train", "val", "test"):
        img_dir = root / "images" / split
        if not img_dir.is_dir():
            continue
        for p in img_dir.iterdir():
            if p.stem.startswith("oi_"):
                ids.add(p.stem[3:])
    return ids


def scan_openimages(
    csv_path: Path,
    already: set[str],
    max_elephant: int,
    max_train: int,
    max_tree_neg: int,
) -> tuple[dict[str, list[tuple[int, float, float, float, float]]], list[str]]:
    """Scan OpenImages bbox CSV for extra elephants, trains, and pure tree negatives."""
    boxes_by_id: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    has_target: set[str] = set()
    has_tree: set[str] = set()
    ele_ids: set[str] = set()
    train_ids: set[str] = set()

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 8:
                continue
            image_id, _src, label = row[0], row[1], row[2]
            if image_id in already:
                continue
            if label in OI_TREE_CLASSES:
                has_tree.add(image_id)
            cid = OI_TARGET_CLASSES.get(label)
            if cid is None:
                continue
            has_target.add(image_id)
            if cid == 0 and len(ele_ids) < max_elephant:
                ele_ids.add(image_id)
            elif cid == 1 and len(train_ids) < max_train:
                train_ids.add(image_id)
            elif image_id not in ele_ids and image_id not in train_ids:
                continue
            try:
                xmin, xmax, ymin, ymax = (float(row[i]) for i in (4, 5, 6, 7))
            except ValueError:
                continue
            w = xmax - xmin
            h = ymax - ymin
            if w <= 0.01 or h <= 0.01:
                continue
            cx = (xmin + xmax) / 2.0
            cy = (ymin + ymax) / 2.0
            boxes_by_id[image_id].append((cid, cx, cy, w, h))

    keep_pos = ele_ids | train_ids
    selected_pos = {img_id: boxes_by_id[img_id] for img_id in keep_pos if boxes_by_id[img_id]}
    tree_neg = [img_id for img_id in has_tree if img_id not in has_target][:max_tree_neg]
    return selected_pos, tree_neg


def download_oi_image(image_id: str, oi_split: str, out_img: Path) -> bool:
    """Download one OpenImages JPEG."""
    if out_img.is_file() and out_img.stat().st_size > 1000:
        return True
    url = f"https://s3.amazonaws.com/open-images-dataset/{oi_split}/{image_id}.jpg"
    try:
        resp = requests.get(url, timeout=20, verify=False)
        if resp.status_code == 200 and len(resp.content) > 1000:
            out_img.parent.mkdir(parents=True, exist_ok=True)
            out_img.write_bytes(resp.content)
            return True
    except Exception:
        pass
    return False


def write_yolo_label(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    """Write YOLO format label file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{cid} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}" for cid, cx, cy, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def autolabel_folder(
    model: YOLO,
    src_dir: Path,
    out_img_dir: Path,
    out_lbl_dir: Path,
    prefix: str,
    conf: float = 0.35,
) -> int:
    """Auto-label real Asian/Indian elephant images with existing best detector."""
    if not src_dir.is_dir():
        return 0
    files = sorted(
        p for p in src_dir.iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    )
    added = 0
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)
    for img_path in files:
        dest_name = f"{prefix}_{img_path.stem}{img_path.suffix.lower()}"
        dest_img = out_img_dir / dest_name
        dest_lbl = out_lbl_dir / f"{prefix}_{img_path.stem}.txt"
        if dest_img.is_file() and dest_lbl.is_file():
            added += 1
            continue
        results = model.predict(str(img_path), conf=conf, imgsz=512, verbose=False, device=0)
        boxes: list[tuple[int, float, float, float, float]] = []
        if results:
            r = results[0]
            h, w = r.orig_shape[:2]
            if r.boxes is not None and w > 0 and h > 0:
                for cls_t, xyxy_t in zip(r.boxes.cls, r.boxes.xyxy):
                    cid = int(cls_t.item())
                    if cid != 0:
                        continue
                    x1, y1, x2, y2 = [float(v) for v in xyxy_t.tolist()]
                    bw = max(0.0, min(1.0, (x2 - x1) / w))
                    bh = max(0.0, min(1.0, (y2 - y1) / h))
                    cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                    cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                    if bw > 0.02 and bh > 0.02:
                        boxes.append((0, cx, cy, bw, bh))
        if not boxes:
            continue
        shutil.copy2(img_path, dest_img)
        write_yolo_label(dest_lbl, boxes)
        added += 1
    return added


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="data/datasets/elephant_crossing")
    parser.add_argument("--weights", default="models/elephant_crossing_best.pt")
    parser.add_argument("--max-oi-elephants", type=int, default=500)
    parser.add_argument("--max-oi-trains", type=int, default=500)
    parser.add_argument("--max-oi-trees", type=int, default=300)
    args = parser.parse_args()

    root = Path(args.dataset)
    already = existing_oi_ids(root)
    print(f"Existing OI images in corpus: {len(already)}")

    # 1. Auto-label real Asian/Indian elephants from archive/dataset
    model = YOLO(args.weights)
    asian_train = autolabel_folder(
        model,
        Path("archive/dataset/train/Asian"),
        root / "images/train",
        root / "labels/train",
        "asian_ele_tr",
    )
    asian_val = autolabel_folder(
        model,
        Path("archive/dataset/test/Asian"),
        root / "images/val",
        root / "labels/val",
        "asian_ele_val",
    )
    extra_ele = autolabel_folder(
        model,
        Path("diff types of animals/animals/animals/elephant"),
        root / "images/train",
        root / "labels/train",
        "real_ele",
    )
    print(f"Auto-labeled real Asian/Indian elephants: train={asian_train}, val={asian_val}, extra={extra_ele}")

    # 2. Download extra OpenImages elephants, trains, and forest/tree hard negatives
    meta = Path("data/datasets/openimages/meta")
    splits = [
        ("train", meta / "oidv6-train-annotations-bbox.csv", "train", args.max_oi_elephants, args.max_oi_trains, args.max_oi_trees),
        ("validation", meta / "validation-annotations-bbox.csv", "val", 120, 120, 60),
    ]
    for oi_split, csv_path, target_split, m_ele, m_trn, m_tree in splits:
        if not csv_path.is_file():
            continue
        pos, neg = scan_openimages(csv_path, already, m_ele, m_trn, m_tree)
        print(f"OpenImages {oi_split}: selected pos={len(pos)}, tree_neg={len(neg)}")
        jobs = [(img_id, boxes) for img_id, boxes in pos.items()] + [(img_id, []) for img_id in neg]
        ok_count = 0
        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = {}
            for img_id, boxes in jobs:
                out_img = root / "images" / target_split / f"oi_{img_id}.jpg"
                futs[pool.submit(download_oi_image, img_id, oi_split, out_img)] = (img_id, boxes)
            for fut in as_completed(futs):
                img_id, boxes = futs[fut]
                if fut.result():
                    out_lbl = root / "labels" / target_split / f"oi_{img_id}.txt"
                    write_yolo_label(out_lbl, boxes)
                    ok_count += 1
        print(f"OpenImages {oi_split} downloaded & labeled: {ok_count}/{len(jobs)}")

    # 3. Print final distribution
    names = {0: "elephant", 1: "train", 2: "person", 3: "cow", 4: "buffalo", 5: "rhino", 6: "zebra"}
    for split in ("train", "val", "test"):
        c: Counter[str] = Counter()
        empty = 0
        lbl_dir = root / "labels" / split
        files = list(lbl_dir.glob("*.txt")) if lbl_dir.exists() else []
        for f in files:
            lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            for l in lines:
                c[names.get(int(l.split()[0]), l.split()[0])] += 1
        print(f"FINAL {split}: files={len(files)}, tree_negatives={empty}, counts={dict(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

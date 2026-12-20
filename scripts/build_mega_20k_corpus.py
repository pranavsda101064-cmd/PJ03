"""Build a 20,000+ real image and video-frame corpus for Elephant Crossing."""

from __future__ import annotations

import csv
import hashlib
import json
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import requests
import urllib3
from ultralytics import YOLO

urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Target dataset classes: 0:elephant, 1:train, 2:person, 3:cow, 4:buffalo, 5:rhino, 6:zebra
COCO_TO_TARGET = {
    22: 0,  # elephant
    7: 1,   # train
    1: 2,   # person
    21: 3,  # cow
    24: 6,  # zebra
}

OI_TO_TARGET = {
    "/m/0bwd_0j": 0,  # Elephant
    "/m/07jdr": 1,    # Train
    "/m/01g317": 2,   # Person
    "/m/01xq0k1": 3,  # Cattle -> cow
    "/m/03d443": 5,   # Rhinoceros -> rhino
    "/m/0898b": 6,    # Zebra -> zebra
}
OI_TREE_CLASSES = {"/m/07j7r", "/m/0cdl1"}


def _split_for_key(key: str) -> str:
    h = int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16)
    return "val" if (h % 10 == 0) else "train"


def _write_label(path: Path, boxes: list[tuple[int, float, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _download_url(url: str, out_path: Path) -> bool:
    if out_path.is_file() and out_path.stat().st_size > 1000:
        return True
    try:
        resp = requests.get(url, timeout=15, verify=False)
        if resp.status_code == 200 and len(resp.content) > 1000:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_bytes(resp.content)
            return True
    except Exception:
        pass
    return False


def existing_stems(root: Path) -> set[str]:
    stems: set[str] = set()
    for split in ("train", "val", "test"):
        d = root / "images" / split
        if d.is_dir():
            for p in d.iterdir():
                stems.add(p.stem)
    return stems


def collect_coco(root: Path, already: set[str]) -> list[tuple[str, str, str, list[tuple[int, float, float, float, float]]]]:
    """Collect COCO train2017 elephant, train, cow, zebra images."""
    zip_path = Path("data/datasets/raw/annotations_trainval2017.zip")
    if not zip_path.is_file():
        return []
    with zipfile.ZipFile(zip_path) as z:
        coco = json.load(z.open("annotations/instances_train2017.json"))

    img_map = {int(im["id"]): im for im in coco["images"]}
    ann_by_img: dict[int, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    by_cls: dict[int, set[int]] = defaultdict(set)
    limits = {0: 2200, 1: 3600, 3: 1500, 6: 1500}

    for ann in coco["annotations"]:
        if ann.get("iscrowd", 0):
            continue
        cid = COCO_TO_TARGET.get(int(ann["category_id"]))
        if cid is None:
            continue
        img_id = int(ann["image_id"])
        im = img_map.get(img_id)
        if im is None:
            continue
        iw, ih = float(im["width"]), float(im["height"])
        x, y, bw, bh = [float(v) for v in ann["bbox"]]
        if iw <= 0 or ih <= 0 or bw <= 2 or bh <= 2:
            continue
        cx = max(0.0, min(1.0, (x + bw / 2.0) / iw))
        cy = max(0.0, min(1.0, (y + bh / 2.0) / ih))
        nw = max(0.0, min(1.0, bw / iw))
        nh = max(0.0, min(1.0, bh / ih))
        ann_by_img[img_id].append((cid, cx, cy, nw, nh))
        if cid in limits and len(by_cls[cid]) < limits[cid]:
            by_cls[cid].add(img_id)

    selected = set().union(*by_cls.values())
    jobs: list[tuple[str, str, str, list[tuple[int, float, float, float, float]]]] = []
    for img_id in selected:
        im = img_map[img_id]
        fname = im["file_name"]
        stem = f"coco2017_{Path(fname).stem}"
        if stem in already or Path(fname).stem in already:
            continue
        split = _split_for_key(stem)
        url = f"http://images.cocodataset.org/train2017/{fname}"
        jobs.append((stem, split, url, ann_by_img[img_id]))
    return jobs


def collect_openimages(root: Path, already: set[str]) -> list[tuple[str, str, str, list[tuple[int, float, float, float, float]]]]:
    """Collect OpenImages train elephants, trains, cattle, rhinos, zebras, and tree negatives."""
    csv_path = Path("data/datasets/openimages/meta/oidv6-train-annotations-bbox.csv")
    if not csv_path.is_file():
        return []
    boxes_by_id: dict[str, list[tuple[int, float, float, float, float]]] = defaultdict(list)
    has_target: set[str] = set()
    has_tree: set[str] = set()
    by_cls: dict[int, set[str]] = defaultdict(set)
    limits = {0: 1800, 1: 4000, 3: 1500, 5: 600, 6: 700}

    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for row in reader:
            if len(row) < 8:
                continue
            image_id, _src, label = row[0], row[1], row[2]
            if f"oi_{image_id}" in already:
                continue
            if label in OI_TREE_CLASSES:
                has_tree.add(image_id)
            cid = OI_TO_TARGET.get(label)
            if cid is None:
                continue
            has_target.add(image_id)
            if cid in limits and len(by_cls[cid]) < limits[cid]:
                by_cls[cid].add(image_id)
            try:
                xmin, xmax, ymin, ymax = (float(row[i]) for i in (4, 5, 6, 7))
            except ValueError:
                continue
            w, h = xmax - xmin, ymax - ymin
            if w <= 0.01 or h <= 0.01:
                continue
            boxes_by_id[image_id].append((cid, (xmin + xmax) / 2.0, (ymin + ymax) / 2.0, w, h))

    selected_pos = set().union(*by_cls.values())
    tree_negs = [iid for iid in has_tree if iid not in has_target][:2000]

    jobs: list[tuple[str, str, str, list[tuple[int, float, float, float, float]]]] = []
    for iid in selected_pos:
        if not boxes_by_id[iid]:
            continue
        stem = f"oi_{iid}"
        jobs.append((stem, _split_for_key(stem), f"https://s3.amazonaws.com/open-images-dataset/train/{iid}.jpg", boxes_by_id[iid]))
    for iid in tree_negs:
        stem = f"oi_{iid}"
        jobs.append((stem, _split_for_key(stem), f"https://s3.amazonaws.com/open-images-dataset/train/{iid}.jpg", []))
    return jobs


def extract_real_video_frames(root: Path, already: set[str]) -> int:
    """Extract and auto-label frames from real wildlife crossing videos."""
    media_dir = Path("data/test_media/elephant_crossing")
    if not media_dir.is_dir():
        return 0
    model = YOLO("models/elephant_crossing_best.pt")
    added = 0
    for vid in sorted(media_dir.iterdir()):
        if vid.suffix.lower() not in {".webm", ".mp4", ".ogv", ".avi", ".mov"}:
            continue
        if vid.name.startswith("synthetic_"):
            continue
        cap = cv2.VideoCapture(str(vid))
        idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if idx % 10 == 0:
                stem = f"vid_{vid.stem}_{idx:05d}"
                if stem not in already:
                    res = model.predict(frame, conf=0.45, imgsz=512, device=0, verbose=False)
                    boxes: list[tuple[int, float, float, float, float]] = []
                    if res and res[0].boxes is not None:
                        h, w = frame.shape[:2]
                        for c_t, xy_t in zip(res[0].boxes.cls, res[0].boxes.xyxy):
                            cid = int(c_t.item())
                            x1, y1, x2, y2 = [float(v) for v in xy_t.tolist()]
                            bw = max(0.0, min(1.0, (x2 - x1) / w))
                            bh = max(0.0, min(1.0, (y2 - y1) / h))
                            cx = max(0.0, min(1.0, ((x1 + x2) / 2.0) / w))
                            cy = max(0.0, min(1.0, ((y1 + y2) / 2.0) / h))
                            if bw > 0.02 and bh > 0.02:
                                boxes.append((cid, cx, cy, bw, bh))
                    if boxes:
                        split = _split_for_key(stem)
                        img_out = root / "images" / split / f"{stem}.jpg"
                        lbl_out = root / "labels" / split / f"{stem}.txt"
                        img_out.parent.mkdir(parents=True, exist_ok=True)
                        cv2.imwrite(str(img_out), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        _write_label(lbl_out, boxes)
                        added += 1
            idx += 1
        cap.release()
    return added


def main() -> int:
    root = Path("data/datasets/elephant_crossing")
    already = existing_stems(root)
    print(f"Existing images in corpus: {len(already)}")

    vid_added = extract_real_video_frames(root, already)
    print(f"Extracted real video frames: {vid_added}")

    coco_jobs = collect_coco(root, already)
    oi_jobs = collect_openimages(root, already)
    all_jobs = coco_jobs + oi_jobs
    print(f"Queued downloads: COCO={len(coco_jobs)}, OpenImages={len(oi_jobs)}, Total={len(all_jobs)}")

    done = 0
    ok = 0
    with ThreadPoolExecutor(max_workers=24) as pool:
        futs = {}
        for stem, split, url, boxes in all_jobs:
            out_img = root / "images" / split / f"{stem}.jpg"
            futs[pool.submit(_download_url, url, out_img)] = (stem, split, boxes)
        for fut in as_completed(futs):
            done += 1
            stem, split, boxes = futs[fut]
            if fut.result():
                _write_label(root / "labels" / split / f"{stem}.txt", boxes)
                ok += 1
            if done % 1000 == 0:
                print(f"Progress: {done}/{len(all_jobs)} downloaded_ok={ok}")

    print(f"Downloads finished: {ok}/{len(all_jobs)}")
    names = {0: "elephant", 1: "train", 2: "person", 3: "cow", 4: "buffalo", 5: "rhino", 6: "zebra"}
    for split in ("train", "val", "test"):
        c: Counter[str] = Counter()
        empty = 0
        files = list((root / "labels" / split).glob("*.txt"))
        for f in files:
            lines = [l.strip() for l in f.read_text().splitlines() if l.strip()]
            if not lines:
                empty += 1
            for l in lines:
                c[names.get(int(l.split()[0]), l.split()[0])] += 1
        print(f"FINAL {split}: files={len(files)}, tree_neg={empty}, counts={dict(c)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

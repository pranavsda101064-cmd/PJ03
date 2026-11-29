"""Tests for dataset conversion, label formatting, and training dry run."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from common.config import DatasetConfig, TrainDetectorConfig, TrainingConfig, load_training
from scripts import prepare_dataset, train_detector
from scripts.prepare_dataset import ImageRecord


def test_normalize_and_class_mapping():
    classes = ["person", "elephant", "tiger"]
    class_map = prepare_dataset.build_class_map(classes)
    assert class_map["person"] == 0
    assert class_map["elephant"] == 1
    assert prepare_dataset.resolve_class("Tiger", class_map) == 2
    assert prepare_dataset.resolve_class("Human", class_map) == 0
    assert prepare_dataset.resolve_class("traffic light", class_map) is None


def test_yolo_label_formatting():
    line = prepare_dataset.format_yolo_line(3, (0.5, 0.25, 0.125, 0.1))
    assert line == "3 0.500000 0.250000 0.125000 0.100000"
    box = prepare_dataset.xywh_to_yolo(10.0, 5.0, 20.0, 10.0, 100.0, 50.0)
    assert box == (0.2, 0.2, 0.2, 0.2)
    assert prepare_dataset.format_yolo_line(0, box) == "0 0.200000 0.200000 0.200000 0.200000"


def test_coco_converter_tiny_synthetic(tmp_path):
    annotations = {
        "images": [
            {"id": 1, "file_name": "a.jpg", "width": 100, "height": 50},
            {"id": 2, "file_name": "b.jpg", "width": 200, "height": 100},
        ],
        "categories": [
            {"id": 1, "name": "person"},
            {"id": 2, "name": "traffic light"},
        ],
        "annotations": [
            {"image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10]},
            {"image_id": 1, "category_id": 2, "bbox": [0, 0, 10, 10]},
            {"image_id": 2, "category_id": 1, "bbox": [0, 0, 100, 50]},
        ],
    }
    coco_json = tmp_path / "instances.json"
    coco_json.write_text(json.dumps(annotations), encoding="utf-8")
    class_map = prepare_dataset.build_class_map(["person", "cat"])
    records, skipped = prepare_dataset.coco_records(coco_json, tmp_path, class_map)
    assert len(records) == 2
    assert skipped["traffic light"] == 1
    first = next(record for record in records if record.name == "a.jpg")
    assert first.boxes == [(0, 0.2, 0.2, 0.2, 0.2)]
    second = next(record for record in records if record.name == "b.jpg")
    assert second.boxes == [(0, 0.25, 0.25, 0.5, 0.5)]


def test_openimages_converter_best_effort(tmp_path):
    descriptions = tmp_path / "class-descriptions-boxable.csv"
    descriptions.write_text("/m/01g317,Person\n/m/0zzzzzz,Unknown thing\n", encoding="utf-8")
    annotation_csv = tmp_path / "train-annotations-bbox.csv"
    annotation_csv.write_text(
        "ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax\n"
        "img1,xclick,/m/01g317,1,0.1,0.3,0.2,0.6\n"
        "img1,xclick,/m/0zzzzzz,1,0.0,0.1,0.0,0.1\n",
        encoding="utf-8",
    )
    class_map = prepare_dataset.build_class_map(["person", "cat"])
    records, skipped = prepare_dataset.openimages_records(annotation_csv, tmp_path, class_map)
    assert len(records) == 1
    assert records[0].boxes == [pytest.approx((0, 0.2, 0.4, 0.2, 0.4))]
    assert skipped["Unknown thing"] == 1


def test_split_records_is_deterministic():
    records = [ImageRecord(name=f"{index}.jpg", source=Path(f"{index}.jpg")) for index in range(20)]
    splits = prepare_dataset.split_records(records, val_fraction=0.2, test_fraction=0.1)
    assert {key: len(value) for key, value in splits.items()} == {"train": 14, "val": 4, "test": 2}
    again = prepare_dataset.split_records(records, val_fraction=0.2, test_fraction=0.1)
    assert [record.name for record in splits["test"]] == [record.name for record in again["test"]]


def test_write_dataset_and_data_yaml(tmp_path):
    image = tmp_path / "source.jpg"
    image.write_bytes(b"not a real jpeg")
    record = ImageRecord(name="source.jpg", source=image, boxes=[(0, 0.5, 0.5, 0.2, 0.2)])
    output = tmp_path / "out"
    summary = prepare_dataset.write_dataset({"train": [record], "val": [], "test": []}, output, ["person", "cat"])
    assert summary.image_count == 1
    assert (output / "images" / "train" / "source.jpg").is_file()
    label = (output / "labels" / "train" / "source.txt").read_text(encoding="utf-8")
    assert label.strip() == "0 0.500000 0.500000 0.200000 0.200000"
    data = yaml.safe_load((output / "data.yaml").read_text(encoding="utf-8"))
    assert data["names"][0] == "person"
    assert data["names"][1] == "cat"
    assert data["train"] == "images/train"


def test_write_dataset_dry_run_writes_nothing(tmp_path):
    image = tmp_path / "source.jpg"
    image.write_bytes(b"data")
    record = ImageRecord(name="source.jpg", source=image, boxes=[(0, 0.5, 0.5, 0.2, 0.2)])
    output = tmp_path / "out"
    summary = prepare_dataset.write_dataset({"train": [record]}, output, ["person"], dry_run=True)
    assert summary.dry_run is True
    assert not output.exists()


def test_prepare_dataset_end_to_end(tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"data")
    annotations = {
        "images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 100}],
        "categories": [{"id": 1, "name": "person"}],
        "annotations": [{"image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20]}],
    }
    coco_json = tmp_path / "instances.json"
    coco_json.write_text(json.dumps(annotations), encoding="utf-8")
    output = tmp_path / "out"
    cfg = TrainingConfig(
        dataset=DatasetConfig(
            classes=["person"],
            yaml=str(output / "data.yaml"),
            val_fraction=0.0,
            test_fraction=0.0,
        ),
        detector=TrainDetectorConfig(),
    )
    summary = prepare_dataset.prepare_dataset(
        cfg,
        coco_json=coco_json,
        images=tmp_path,
        output=output,
    )
    assert summary.image_count == 1
    assert summary.box_count == 1
    assert (output / "data.yaml").is_file()
    assert (output / "labels" / "train" / "a.txt").is_file()
    assert summary.split_counts["train"] == 1


def test_training_dry_run_accepts_shipped_config(capsys):
    cfg = load_training()
    plan = train_detector.build_plan(cfg)
    assert plan.ok
    assert plan.classes
    assert plan.base_weights == "yolo11n.pt"
    code = train_detector.dry_run(cfg)
    output = capsys.readouterr().out
    assert code == 0
    assert "config valid" in output
    assert "training plan" in output


def test_training_dry_run_rejects_empty_classes(capsys):
    cfg = TrainingConfig(
        dataset=DatasetConfig(classes=[], yaml="missing/data.yaml"),
        detector=TrainDetectorConfig(),
    )
    plan = train_detector.build_plan(cfg)
    assert not plan.ok
    assert any("classes" in error for error in plan.errors)
    code = train_detector.dry_run(cfg)
    output = capsys.readouterr().out
    assert code == 1
    assert "config invalid" in output


def test_factory_modes_available_in_training_docs():
    docs = Path("docs/training.md").read_text(encoding="utf-8")
    assert "yolo11n" in docs
    assert "4 GB" in docs
    assert "mode: world" in docs
    datasets = Path("docs/datasets.md").read_text(encoding="utf-8")
    assert "tiger is not in COCO" in datasets
    assert "Open Images V7" in datasets
    for name in ("COCO 2017", "Caltech Camera Traps", "CrowdHuman"):
        assert name in datasets

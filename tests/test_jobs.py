"""Tests for offline media analysis jobs."""

from __future__ import annotations

import time

import cv2
import numpy as np

from common.config import load_perception
from common.schemas import Event, Track
from perception.jobs import JobManager


class FakeTracker:
    """Dependency free tracker used to avoid loading YOLO in tests."""

    def __init__(self, delay_s: float = 0.0) -> None:
        self.calls = 0
        self.delay_s = delay_s

    def update(self, detections, frame):
        self.calls += 1
        if self.delay_s:
            time.sleep(self.delay_s)
        left = 4 + (self.calls % 12)
        return [Track(track_id=1, label="person", conf=0.9, box=[left, 4, left + 20, 28])]


class FakeBehaviour:
    """Behaviour engine fake that tags every track with a fixed label."""

    def __init__(self) -> None:
        self.updates = 0
        self.last_ts = 0.0
        self.reset_calls = 0

    def update(self, tracks, ts, frame_shape):
        self.updates += 1
        self.last_ts = ts
        return [track.model_copy(update={"behaviour": "standing", "speed": 0.02}) for track in tracks]

    def drain_events(self):
        if self.updates == 2:
            return [Event(id="b1", ts=self.last_ts, type="posture_change", track_id=1, label="person")]
        return []

    def reset(self) -> None:
        self.reset_calls += 1

    def summarize(self):
        return []

    def segments(self):
        return []


def make_video(path, frames: int = 24, size=(64, 48), fps: float = 10.0) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    assert writer.isOpened(), "mp4v video writer unavailable"
    for index in range(frames):
        frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
        left = 4 + (index % 20)
        cv2.rectangle(frame, (left, 4), (left + 20, 28), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()


def make_image(path, size=(80, 60)) -> None:
    frame = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    cv2.rectangle(frame, (10, 10), (40, 40), (0, 180, 255), -1)
    assert cv2.imwrite(str(path), frame)


def build_manager(tmp_path, monkeypatch, delay_s: float = 0.0) -> JobManager:
    monkeypatch.setattr("perception.jobs._scene_graph_class", lambda: None)
    cfg = load_perception().jobs.model_copy(
        update={"directory": str(tmp_path / "jobs"), "analysis_fps": 5.0, "max_side": 320}
    )
    return JobManager(
        cfg,
        load_perception(),
        tracker_factory=lambda: FakeTracker(delay_s),
        behaviour_factory=lambda: FakeBehaviour(),
    )


def wait_for(manager: JobManager, job_id: str, timeout: float = 20.0):
    deadline = time.time() + timeout
    status = manager.get(job_id)
    while time.time() < deadline:
        status = manager.get(job_id)
        assert status is not None
        if status.status in {"done", "failed", "cancelled"}:
            return status
        time.sleep(0.05)
    raise AssertionError(f"job {job_id} did not finish, last status {status}")


def test_video_job_produces_report_and_outputs(tmp_path, monkeypatch):
    manager = build_manager(tmp_path, monkeypatch)
    video = tmp_path / "clip.mp4"
    try:
        make_video(video)
        job = manager.submit(video)
        assert job.status == "queued"
        assert job.kind == "video"
        status = wait_for(manager, job.id)
        assert status.status == "done", status.error
        assert status.progress == 1.0
        assert status.report is not None
        assert status.report.kind == "video"
        assert status.report.frames >= 1
        assert status.report.objects
        assert status.report.objects[0].behaviour == "standing"
        assert status.annotated_path
        assert status.thumbnail_path
        assert manager.file(job.id, "report") is not None
        assert manager.file(job.id, "video") is not None
        assert manager.file(job.id, "thumb") is not None
        assert manager.file(job.id, "../escape") is None
        assert manager.file(job.id, "annotated.mp4") is not None
        assert manager.latest_report() is not None
        assert manager.get("missing") is None
    finally:
        manager.close()


def test_image_job_produces_annotated_image(tmp_path, monkeypatch):
    manager = build_manager(tmp_path, monkeypatch)
    image = tmp_path / "photo.png"
    make_image(image)
    try:
        job = manager.submit(image)
        status = wait_for(manager, job.id)
        assert status.status == "done", status.error
        assert status.kind == "image"
        assert status.report is not None
        assert status.report.kind == "image"
        assert status.report.frames == 1
        assert status.annotated_path
        annotated = manager.file(job.id, "annotated")
        assert annotated is not None and annotated.suffix == ".jpg"
        assert manager.file(job.id, "thumb") is not None
    finally:
        manager.close()


def test_cancel_running_job(tmp_path, monkeypatch):
    manager = build_manager(tmp_path, monkeypatch, delay_s=0.02)
    video = tmp_path / "long.mp4"
    make_video(video, frames=120)
    try:
        job = manager.submit(video)
        deadline = time.time() + 5.0
        status = manager.get(job.id)
        while time.time() < deadline and (status is None or status.status != "running"):
            time.sleep(0.02)
            status = manager.get(job.id)
        assert status is not None and status.status == "running"
        assert manager.cancel(job.id) is True
        status = wait_for(manager, job.id)
        assert status.status == "cancelled"
        assert manager.cancel(job.id) is False
    finally:
        manager.close()


def test_submit_rejects_missing_and_bad_kind(tmp_path, monkeypatch):
    manager = build_manager(tmp_path, monkeypatch)
    try:
        try:
            manager.submit(tmp_path / "missing.mp4")
        except ValueError:
            pass
        else:
            raise AssertionError("missing file should raise")
        image = tmp_path / "photo.png"
        make_image(image)
        try:
            manager.submit(image, "audio")
        except ValueError:
            pass
        else:
            raise AssertionError("bad kind should raise")
    finally:
        manager.close()


def test_list_returns_newest_first(tmp_path, monkeypatch):
    manager = build_manager(tmp_path, monkeypatch)
    image = tmp_path / "photo.png"
    make_image(image)
    try:
        first = manager.submit(image)
        wait_for(manager, first.id)
        second = manager.submit(image)
        wait_for(manager, second.id)
        jobs = manager.list()
        assert jobs[0].id == second.id
        assert len(jobs) == 2
    finally:
        manager.close()

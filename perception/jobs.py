"""Offline media analysis jobs for images and videos."""

from __future__ import annotations

import logging
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

import cv2
import numpy as np

from common.config import JobsConfig, PerceptionConfig
from common.schemas import (
    Event,
    JobStatus,
    SceneReport,
    Track,
    TrackSummary,
    ZoneSummary,
)
from perception.events import EventEngine

LOGGER = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}

Factory = Callable[..., Any]


class _JobCancelled(Exception):
    """Raised inside a job when a cancel request is observed."""


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def _call_factory(factory: Factory, *args: Any) -> Any:
    try:
        return factory(*args)
    except TypeError:
        return factory()


def _resize(frame: np.ndarray, max_side: int) -> np.ndarray:
    height, width = frame.shape[:2]
    longest = max(height, width)
    if max_side <= 0 or longest <= max_side:
        return frame
    scale = max_side / longest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


def _scene_graph_class() -> Any | None:
    try:
        from perception.scene import SceneGraph

        return SceneGraph
    except Exception:
        LOGGER.debug("scene graph unavailable", exc_info=True)
        return None


def _behaviour_engine_class() -> Any | None:
    try:
        from perception.behaviour import BehaviourEngine

        return BehaviourEngine
    except Exception:
        LOGGER.debug("behaviour engine unavailable", exc_info=True)
        return None


def _annotate(frame: np.ndarray, tracks: list[Track]) -> np.ndarray:
    canvas = frame.copy()
    for track in tracks:
        x1, y1, x2, y2 = (int(v) for v in track.box)
        color = (0, 165, 255) if track.label == "person" else (255, 200, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{track.label}:{track.track_id}"
        if track.behaviour:
            label += f" {track.behaviour}"
        if track.zone:
            label += f" [{track.zone}]"
        cv2.putText(canvas, label, (x1, max(12, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return canvas


class _FallbackScene:
    """Minimal SceneGraph compatible accumulator used before scene.py exists."""

    def __init__(
        self,
        report_id: str | None = None,
        media_path: str | None = None,
        kind: str = "video",
    ) -> None:
        self.id = report_id or uuid4().hex[:12]
        self.kind = kind
        self.media_path = media_path
        self.started_ts = time.time()
        self._tracks: dict[int, dict[str, Any]] = {}
        self._events: list[Event] = []
        self._zones: dict[str, Any] = {}
        self._summary = ""
        self._frames = 0

    def observe(self, tracks: list[Track], ts: float, frame_shape: tuple[int, ...]) -> None:
        self._frames += 1
        for track in tracks:
            entry = self._tracks.get(track.track_id)
            if entry is None:
                entry = {
                    "track_id": track.track_id,
                    "label": track.label,
                    "first_ts": ts,
                    "last_ts": ts,
                    "frames": 0,
                    "zones": [],
                    "behaviour": track.behaviour or "unknown",
                    "max_speed": 0.0,
                    "path": [],
                }
                self._tracks[track.track_id] = entry
            entry["last_ts"] = ts
            entry["frames"] += 1
            entry["behaviour"] = track.behaviour or entry["behaviour"]
            entry["max_speed"] = max(float(entry["max_speed"]), float(track.speed))
            if track.zone and track.zone not in entry["zones"]:
                entry["zones"].append(track.zone)
            x1, y1, x2, y2 = track.box
            entry["path"].append([(x1 + x2) / 2.0, (y1 + y2) / 2.0])

    def add_events(self, events: list[Event]) -> None:
        self._events.extend(events)

    def add_zones(self, zones: dict[str, Any]) -> None:
        self._zones = dict(zones or {})

    def set_summary(self, text: str) -> None:
        self._summary = text

    def build(
        self,
        metadata: dict[str, Any] | None = None,
        duration_s: float | None = None,
        fps: float | None = None,
    ) -> SceneReport:
        objects = [
            TrackSummary(
                track_id=entry["track_id"],
                label=entry["label"],
                first_ts=entry["first_ts"],
                last_ts=entry["last_ts"],
                frames=entry["frames"],
                zones=list(entry["zones"]),
                behaviour=entry["behaviour"],
                max_speed=entry["max_speed"],
                path=entry["path"],
            )
            for entry in self._tracks.values()
        ]
        zone_summary: dict[str, ZoneSummary] = {}
        for name in self._zones:
            members = [entry for entry in self._tracks.values() if name in entry["zones"]]
            zone_summary[name] = ZoneSummary(
                count=len(members),
                labels=[entry["label"] for entry in members],
            )
        return SceneReport(
            id=self.id,
            kind="image" if self.kind == "image" else "video",
            media_path=self.media_path,
            started_ts=self.started_ts,
            finished_ts=time.time(),
            duration_s=duration_s,
            frames=self._frames,
            fps=fps,
            objects=objects,
            segments=[],
            events=list(self._events),
            zones=zone_summary,
            summary=self._summary,
            metadata=dict(metadata or {}),
        )


class JobManager:
    """Queue backed offline analysis worker for images and videos."""

    def __init__(
        self,
        cfg: JobsConfig,
        perception: PerceptionConfig,
        tracker_factory: Factory | None = None,
        behaviour_factory: Factory | None = None,
        event_factory: Factory | None = None,
        scene_factory: Factory | None = None,
    ) -> None:
        self.cfg = cfg
        self.perception = perception
        self._tracker_factory = tracker_factory
        self._behaviour_factory = behaviour_factory
        self._event_factory = event_factory
        self._scene_factory = scene_factory
        self.directory = Path(cfg.directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._jobs: dict[str, JobStatus] = {}
        self._cancel: set[str] = set()
        self._lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop = threading.Event()
        self._latest_report: SceneReport | None = None
        self._worker = threading.Thread(target=self._work, name="job-worker", daemon=True)
        self._worker.start()

    def submit(self, path: str | Path, kind: str | None = None) -> JobStatus:
        """Queue one image or video for background analysis."""
        source = Path(path).expanduser()
        if not source.is_file():
            raise ValueError(f"media file not found: {path}")
        resolved_kind = self._infer_kind(source, kind)
        job_id = uuid4().hex[:12]
        job_dir = self.directory / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        status = JobStatus(
            id=job_id,
            kind=resolved_kind,
            path=str(source.resolve()),
            status="queued",
            progress=0.0,
            message="queued",
            created_ts=time.time(),
        )
        with self._lock:
            self._jobs[job_id] = status
        self._queue.put(job_id)
        return status.model_copy(deep=True)

    def get(self, job_id: str) -> JobStatus | None:
        """Return a copy of one job status."""
        with self._lock:
            status = self._jobs.get(job_id)
            return status.model_copy(deep=True) if status is not None else None

    def list(self) -> list[JobStatus]:
        """Return all known jobs, newest first."""
        with self._lock:
            statuses = list(self._jobs.values())
        return [status.model_copy(deep=True) for status in sorted(statuses, key=lambda s: s.created_ts, reverse=True)]

    def cancel(self, job_id: str) -> bool:
        """Request cancellation of a queued or running job."""
        with self._lock:
            status = self._jobs.get(job_id)
            if status is None or status.status in {"done", "failed", "cancelled"}:
                return False
            self._cancel.add(job_id)
            if status.status == "queued":
                status.status = "cancelled"
                status.message = "cancelled"
                status.finished_ts = time.time()
            else:
                status.message = "cancel requested"
            return True

    def file(self, job_id: str, name: str) -> Path | None:
        """Return a safe file path inside one job directory."""
        with self._lock:
            status = self._jobs.get(job_id)
        if status is None:
            return None
        job_dir = (self.directory / job_id).resolve()
        aliases: dict[str, str | None] = {
            "video": status.annotated_path if status.kind == "video" else None,
            "image": status.annotated_path if status.kind == "image" else None,
            "annotated": status.annotated_path,
            "thumb": status.thumbnail_path,
            "report": str(job_dir / "report.json"),
        }
        if name in aliases:
            target = aliases[name]
            if target is None:
                return None
            candidate = Path(target).resolve()
            return candidate if candidate.is_file() else None
        if not name or Path(name).name != name or name in {".", ".."}:
            return None
        candidate = (job_dir / name).resolve()
        if candidate.parent != job_dir:
            return None
        return candidate if candidate.is_file() else None

    def latest_report(self) -> SceneReport | None:
        """Return the most recently completed scene report."""
        with self._lock:
            if self._latest_report is not None:
                return self._latest_report.model_copy(deep=True)
            candidates = [s for s in self._jobs.values() if s.report is not None]
        if not candidates:
            return None
        latest = max(candidates, key=lambda s: s.finished_ts or s.created_ts)
        return latest.report.model_copy(deep=True) if latest.report is not None else None

    def close(self) -> None:
        """Stop the worker thread and drop any queued jobs."""
        self._stop.set()
        self._queue.put(None)
        if self._worker.is_alive():
            self._worker.join(timeout=5.0)

    def _infer_kind(self, path: Path, kind: str | None) -> str:
        if kind is not None:
            if kind not in {"image", "video"}:
                raise ValueError("kind must be image or video")
            return kind
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES:
            return "image"
        if suffix in VIDEO_SUFFIXES:
            return "video"
        return "video"

    def _is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancel

    def _work(self) -> None:
        while not self._stop.is_set():
            job_id = self._queue.get()
            if job_id is None:
                return
            self._run_job(job_id)

    def _build_tracker(self) -> Any:
        if self._tracker_factory is not None:
            return _call_factory(self._tracker_factory, self.perception)
        from perception.tracker import create_tracker

        return create_tracker(self.perception.tracker, self.perception.detector)

    def _build_behaviour(self) -> Any | None:
        if not self.perception.behaviour.enabled:
            return None
        if self._behaviour_factory is not None:
            return _call_factory(self._behaviour_factory, self.perception.behaviour)
        engine_class = _behaviour_engine_class()
        if engine_class is None:
            return None
        try:
            return engine_class(self.perception.behaviour)
        except Exception:
            LOGGER.exception("behaviour engine failed to build")
            return None

    def _build_events(self, evidence_dir: Path) -> EventEngine:
        if self._event_factory is not None:
            return _call_factory(self._event_factory, evidence_dir)
        event_cfg = self.perception.events.model_copy(
            update={"save_clips": False, "evidence_dir": str(evidence_dir)}
        )
        return EventEngine(event_cfg, self.perception.zones)

    def _build_scene(self, status: JobStatus) -> Any:
        if self._scene_factory is not None:
            try:
                return self._scene_factory(
                    report_id=status.id,
                    media_path=status.path,
                    kind=status.kind,
                )
            except TypeError:
                return _call_factory(self._scene_factory)
        scene_class = _scene_graph_class()
        if scene_class is None:
            return _FallbackScene(report_id=status.id, media_path=status.path, kind=status.kind)
        try:
            return scene_class(report_id=status.id, media_path=status.path, kind=status.kind)
        except Exception:
            LOGGER.exception("scene graph failed to build, using fallback")
            return _FallbackScene(report_id=status.id, media_path=status.path, kind=status.kind)

    def _run_job(self, job_id: str) -> None:
        with self._lock:
            status = self._jobs.get(job_id)
            if status is None:
                return
            if job_id in self._cancel or status.status == "cancelled":
                status.status = "cancelled"
                status.message = "cancelled"
                status.finished_ts = time.time()
                self._cancel.discard(job_id)
                return
            status.status = "running"
            status.message = "running"
            status.progress = 0.0

        job_dir = self.directory / job_id
        job_dir.mkdir(parents=True, exist_ok=True)
        evidence_dir = job_dir / "evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        try:
            tracker = self._build_tracker()
            behaviour = self._build_behaviour()
            events = self._build_events(evidence_dir)
            scene = self._build_scene(status)
            if status.kind == "image":
                duration, fps, annotated, thumb = self._analyze_image(status, job_dir, tracker, behaviour, events, scene)
            else:
                duration, fps, annotated, thumb = self._analyze_video(status, job_dir, tracker, behaviour, events, scene)
            if self._is_cancelled(job_id):
                raise _JobCancelled()
            summary = self._summary(scene, events)
            scene.set_summary(summary)
            scene.add_zones(events.zones)
            report = scene.build(
                metadata={"source": status.path, "processed_frames": report_frames(scene)},
                duration_s=duration,
                fps=fps,
            )
            report_path = job_dir / "report.json"
            report_path.write_text(report.model_dump_json(indent=2), encoding="utf-8")
            with self._lock:
                status.report = report
                status.annotated_path = str(annotated) if annotated else None
                status.thumbnail_path = str(thumb) if thumb else None
                status.progress = 1.0
                status.message = "done"
                status.status = "done"
                status.finished_ts = time.time()
                self._latest_report = report
        except _JobCancelled:
            with self._lock:
                status.status = "cancelled"
                status.message = "cancelled"
                status.progress = 0.0
                status.finished_ts = time.time()
        except Exception as exc:
            LOGGER.exception("job %s failed", job_id)
            with self._lock:
                status.status = "failed"
                status.message = "failed"
                status.error = str(exc)
                status.finished_ts = time.time()
        finally:
            with self._lock:
                self._cancel.discard(job_id)

    def _summary(self, scene: Any, events: EventEngine) -> str:
        try:
            summaries = scene_objects(scene)
        except Exception:
            summaries = []
        labels: list[str] = []
        for summary in summaries:
            label = summary.get("label") if isinstance(summary, dict) else getattr(summary, "label", None)
            if label and label not in labels:
                labels.append(str(label))
        parts = [f"{len(summaries)} objects tracked"]
        if labels:
            parts.append("labels " + ", ".join(labels[:6]))
        parts.append(f"{len(events.zones)} zones")
        return ", ".join(parts)

    def _process_frame(
        self,
        frame: np.ndarray,
        ts: float,
        tracker: Any,
        behaviour: Any | None,
        events: EventEngine,
        scene: Any,
    ) -> tuple[list[Track], list[Event]]:
        tracks: list[Track] = list(tracker.update([], frame))
        if behaviour is not None:
            tracks = list(behaviour.update(tracks, ts, frame.shape))
        if events.zones:
            for track in tracks:
                track.zone = events.zone_for_track(track, frame.shape)
        new_events = list(events.update(tracks, frame, [], [], ts=ts))
        if behaviour is not None:
            drained = behaviour.drain_events()
            if drained:
                new_events.extend(drained)
        scene.observe(tracks, ts, frame.shape)
        if new_events:
            scene.add_events(new_events)
        return tracks, new_events

    def _analyze_image(
        self,
        status: JobStatus,
        job_dir: Path,
        tracker: Any,
        behaviour: Any | None,
        events: EventEngine,
        scene: Any,
    ) -> tuple[float | None, float | None, Path | None, Path | None]:
        frame = cv2.imread(status.path)
        if frame is None:
            raise RuntimeError(f"cannot read image: {status.path}")
        frame = _resize(frame, self.cfg.max_side)
        with self._lock:
            status.progress = 0.5
        tracks, _ = self._process_frame(frame, 0.0, tracker, behaviour, events, scene)
        annotated = _annotate(frame, tracks)
        annotated_path = job_dir / "annotated.jpg"
        if not cv2.imwrite(str(annotated_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality]):
            raise RuntimeError("failed to write annotated image")
        thumb_path = job_dir / "thumb.jpg"
        cv2.imwrite(str(thumb_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality])
        return 0.0, None, annotated_path, thumb_path

    def _analyze_video(
        self,
        status: JobStatus,
        job_dir: Path,
        tracker: Any,
        behaviour: Any | None,
        events: EventEngine,
        scene: Any,
    ) -> tuple[float | None, float | None, Path | None, Path | None]:
        capture = cv2.VideoCapture(status.path)
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"cannot open video: {status.path}")
        source_fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
        if not source_fps or source_fps <= 0:
            source_fps = 25.0
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = total / source_fps if total > 0 else None
        analysis_fps = max(float(self.cfg.analysis_fps), 0.1)
        interval = 1.0 / analysis_fps
        raw_path = job_dir / "annotated_raw.mp4"
        thumb_path = job_dir / "thumb.jpg"
        final_path = job_dir / "annotated.mp4"
        writer: cv2.VideoWriter | None = None
        frame_index = 0
        processed = 0
        next_ts = 0.0
        wrote_thumb = False
        try:
            while True:
                if self._is_cancelled(status.id):
                    raise _JobCancelled()
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                ts = frame_index / source_fps
                frame_index += 1
                if ts + 1e-9 < next_ts:
                    continue
                next_ts += interval
                frame = _resize(frame, self.cfg.max_side)
                tracks, _ = self._process_frame(frame, ts, tracker, behaviour, events, scene)
                annotated = _annotate(frame, tracks)
                if writer is None:
                    height, width = annotated.shape[:2]
                    writer = cv2.VideoWriter(str(raw_path), _fourcc("mp4v"), analysis_fps, (width, height))
                    if not writer.isOpened():
                        raise RuntimeError("failed to open video writer")
                writer.write(annotated)
                if not wrote_thumb:
                    cv2.imwrite(str(thumb_path), annotated, [int(cv2.IMWRITE_JPEG_QUALITY), self.cfg.jpeg_quality])
                    wrote_thumb = True
                processed += 1
                if total > 0:
                    with self._lock:
                        status.progress = min(0.99, frame_index / total)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if processed == 0:
            raise RuntimeError("no frames processed")
        if self._is_cancelled(status.id):
            raise _JobCancelled()
        annotated_path = self._finalize_video(raw_path, final_path)
        return duration, analysis_fps, annotated_path, thumb_path if wrote_thumb else None

    def _finalize_video(self, raw_path: Path, final_path: Path) -> Path:
        if not raw_path.is_file():
            raise RuntimeError("annotated video was not written")
        if final_path.is_file():
            final_path.unlink()
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            command = [
                ffmpeg,
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(raw_path),
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(final_path),
            ]
            try:
                subprocess.run(command, check=True, timeout=300, capture_output=True)
            except Exception:
                LOGGER.warning("ffmpeg H.264 conversion failed, keeping mp4v output")
        if final_path.is_file() and final_path.stat().st_size > 0:
            try:
                raw_path.unlink()
            except OSError:
                pass
            return final_path
        raw_path.replace(final_path)
        return final_path


def scene_objects(scene: Any) -> list[TrackSummary]:
    """Return tracked object summaries from a scene object when available."""
    private = getattr(scene, "_objects", None)
    if isinstance(private, dict):
        summaries: list[TrackSummary] = []
        for state in private.values():
            summaries.append(
                TrackSummary(
                    track_id=state.track_id,
                    label=state.label,
                    first_ts=state.first_ts,
                    last_ts=state.last_ts,
                    frames=state.frames,
                    zones=list(state.zones),
                    behaviour=state.behaviour,
                    max_speed=round(state.max_speed, 6),
                    path=[list(point) for point in state.path],
                )
            )
        return summaries
    for name in ("objects", "summaries", "tracks"):
        value = getattr(scene, name, None)
        if isinstance(value, list):
            return value
        getter = getattr(scene, name, None)
        if callable(getter):
            result = getter()
            if isinstance(result, list):
                return result
    return []


def report_frames(scene: Any) -> int:
    """Best effort count of observed frames for report metadata."""
    value = getattr(scene, "_frames", None)
    if isinstance(value, int):
        return value
    frames = getattr(scene, "frames", 0)
    return int(frames or 0)

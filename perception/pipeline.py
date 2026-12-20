"""Wire camera, tracking, face, pose, and events into one running loop."""

from __future__ import annotations

import base64
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from common.config import CameraConfig, NetworkConfig, PerceptionConfig
from common.railway_config import load_railway
from common.schemas import Event, FaceResult, FrameSample, PoseResult, State, Track, ZoneSummary
from common.timing import FPSMeter
from common.whatsapp import WhatsAppNotifier, format_alert_message
from perception.camera import create_camera
from perception.classifier import SpeciesClassifier
from perception.depth import DepthEstimator
from perception.events import EventEngine
from perception.face import AdminFaceMatcher
from perception.identity import SpatialIdentity, format_display_id
from perception.pose import create_pose_estimator
from perception.rail import RailwayEngine
from perception.tracker import create_tracker

LOGGER = logging.getLogger(__name__)

FRAME_HISTORY_MAX = 120
FRAME_SAMPLE_MAX_SIDE = 640


def _create_behaviour(cfg: Any) -> Any | None:
    try:
        from perception.behaviour import BehaviourEngine

        return BehaviourEngine(cfg)
    except Exception:
        LOGGER.debug("behaviour engine unavailable", exc_info=True)
        return None


def _rail_elephant_labels(perception: PerceptionConfig) -> set[str]:
    """Return configured elephant class names."""
    labels = set(perception.detector.classes or [])
    return {label for label in labels if "elephant" in label.lower()} or {"elephant"}


def _fit_sample_frame(frame: np.ndarray, max_side: int = FRAME_SAMPLE_MAX_SIDE) -> np.ndarray:
    height, width = frame.shape[:2]
    longest = max(height, width)
    if longest <= max_side:
        return frame.copy()
    scale = max_side / longest
    size = (max(1, int(width * scale)), max(1, int(height * scale)))
    return cv2.resize(frame, size, interpolation=cv2.INTER_AREA)


class PerceptionPipeline:
    """Runs the perception loop and serves the latest state and frames."""

    def __init__(
        self,
        perception: PerceptionConfig,
        network: NetworkConfig | None = None,
        camera: Any | None = None,
        tracker: Any | None = None,
        face: Any | None = None,
        pose: Any | None = None,
        events: EventEngine | None = None,
        behaviour: Any | None = None,
        jobs: Any | None = None,
        classifier: Any | None = None,
        depth: Any | None = None,
        identity: Any | None = None,
        railway: Any | None = None,
    ) -> None:
        self.perception = perception
        self.network = network
        self.camera = camera if camera is not None else create_camera(perception.camera)
        self.tracker = tracker if tracker is not None else create_tracker(perception.tracker, perception.detector)
        self.face = face if face is not None else AdminFaceMatcher(perception.face) if perception.face.enabled else None
        self.pose = pose if pose is not None else create_pose_estimator(perception.pose, perception.detector) if perception.pose.enabled else None
        self.events = events if events is not None else EventEngine(perception.events, perception.zones)
        self.behaviour = behaviour if behaviour is not None else _create_behaviour(perception.behaviour)
        if classifier is None and perception.classifier.enabled and Path(perception.classifier.weights).is_file():
            classifier = SpeciesClassifier(perception.classifier)
        self.classifier = classifier
        self._classifier_calls = 0
        self._species: dict[int, tuple[str, float]] = {}
        self.depth = depth if depth is not None else DepthEstimator(perception.depth)
        self.identity = identity if identity is not None else SpatialIdentity(labels=_rail_elephant_labels(perception))
        cfg = None
        if perception.railway.enabled:
            try:
                cfg = load_railway(perception.railway.config_path)
            except Exception:
                LOGGER.exception("railway config failed to load; safety layer disabled")
        self.railway = railway if railway is not None else RailwayEngine(cfg) if cfg is not None else None
        self.whatsapp = WhatsAppNotifier()
        LOGGER.info("species classifier enabled=%s", self.classifier is not None)
        self._jobs = jobs
        self._history: deque[Event] = deque(maxlen=2000)
        self._recent: deque[Event] = deque(maxlen=10)
        self._frames: deque[tuple[float, np.ndarray, np.ndarray]] = deque(maxlen=FRAME_HISTORY_MAX)
        self._lock = threading.RLock()
        self._state = State(ts=time.time(), fps=0.0, latency_ms=0.0)
        self._latest: np.ndarray | None = None
        self._latest_annotated: np.ndarray | None = None
        self._last_ts = -1.0
        self._started = time.time()
        self._frames_processed = 0
        self._fps = FPSMeter(window=30)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def process(self, frame: np.ndarray, ts: float) -> list[Event]:
        """Run one perception step and update shared state."""
        started = time.perf_counter()
        tracks: list[Track] = list(self.tracker.update([], frame))
        if self.behaviour is not None:
            tracks = list(self.behaviour.update(tracks, ts, frame.shape))
        if self.classifier is not None:
            targets = set(self.perception.classifier.target_labels)
            every = max(1, int(self.perception.classifier.every_n_frames))
            for track in tracks:
                cached = self._species.get(track.track_id)
                if cached is not None:
                    track.species, track.species_conf = cached
                if targets and track.label not in targets:
                    continue
                if track.age_frames % every != 0:
                    continue
                try:
                    self._classifier_calls += 1
                    label, confidence, _top3 = self.classifier.classify(frame, track.box)
                except Exception:
                    LOGGER.exception("species classification failed")
                    continue
                if label and confidence >= self.perception.classifier.min_conf:
                    track.species = label
                    track.species_conf = round(confidence, 4)
                    self._species[track.track_id] = (label, track.species_conf)
        tracks = list(self.identity.assign(tracks, ts, frame.shape, frame=frame))
        tracks = list(self.depth.estimate(tracks, frame, ts))
        person_boxes = [(track.track_id, track.box) for track in tracks if track.label == "person"]
        face_results: list[FaceResult] = self.face.identify(frame, person_boxes) if person_boxes and self.face is not None else []
        pose_results: list[PoseResult] = self.pose.estimate(frame, person_boxes) if person_boxes and self.pose is not None else []
        zones = self.events.zones
        if zones:
            for track in tracks:
                track.zone = self.events.zone_for_track(track, frame.shape)
        railway_alerts: list[tuple[str, int | None, str | None, dict[str, Any]]] = []
        if self.railway is not None:
            tracks, railway_alerts = self.railway.update(tracks, ts, frame.shape)
        new_events = list(self.events.update(tracks, frame, face_results, pose_results, ts=ts))
        for event_type, track_id, label, detail in railway_alerts:
            new_events.append(
                self.events.emit_external(event_type, detail, frame, ts, track_id=track_id, label=label)
            )
        if self.behaviour is not None:
            drained = self.behaviour.drain_events()
            if drained:
                new_events.extend(drained)
        for event in new_events:
            dedup = str(event.detail.get("elephant_id") or event.track_id or "sys")
            if self.whatsapp.should_notify(event.type, dedup):
                detail = dict(event.detail)
                if self.railway is not None:
                    detail.setdefault("train_state", self.railway.train_state)
                    detail.setdefault("train_speed_kmh", self.railway.train_speed_kmh)
                    detail.setdefault("risk_level", self.railway.risk)
                msg = format_alert_message(event.type, detail, zone=event.zone, track_id=event.track_id, ts=event.ts)
                threading.Thread(
                    target=self.whatsapp.send,
                    args=(msg, event.type, detail),
                    daemon=True,
                ).start()
        latency = (time.perf_counter() - started) * 1000.0
        fps = self._fps.tick()
        annotated = self._annotate(frame, tracks, face_results, pose_results)
        history_raw = _fit_sample_frame(frame)
        history_annotated = _fit_sample_frame(annotated)
        with self._lock:
            self._frames_processed += 1
            for event in new_events:
                self._history.append(event)
                self._recent.append(event)
            self._latest = frame.copy()
            self._latest_annotated = annotated
            self._frames.append((ts, history_raw, history_annotated))
            self._state = State(
                ts=ts,
                fps=round(fps, 2),
                latency_ms=round(latency, 2),
                tracks=tracks,
                admin_present=any(result.is_admin for result in face_results),
                zones=self._zone_summary(tracks),
                last_events=list(self._recent),
                risk_level=self.railway.risk if self.railway is not None else "none",
                risk_detail=self.railway.detail if self.railway is not None else {},
                train_state=self.railway.train_state if self.railway is not None else "unknown",
            )
        return new_events

    def _zone_summary(self, tracks: list[Track]) -> dict[str, ZoneSummary]:
        summary: dict[str, ZoneSummary] = {}
        for name in self.events.zones:
            members = [track for track in tracks if track.zone == name]
            summary[name] = ZoneSummary(count=len(members), labels=[track.label for track in members])
        return summary

    def _annotate(
        self,
        frame: np.ndarray,
        tracks: list[Track],
        face_results: list[FaceResult],
        pose_results: list[PoseResult],
    ) -> np.ndarray:
        canvas = frame.copy()
        h, w = canvas.shape[:2]

        # Draw railway corridor zones when configured
        if self.railway is not None:
            zone_styles = [
                ("danger_zone", (0, 158, 245), "DANGER ZONE"),
                ("track_zone", (38, 38, 220), "RAILWAY TRACK"),
            ]
            for attr, zcolor, ztitle in zone_styles:
                poly = getattr(self.railway.cfg, attr, None)
                if poly and len(poly) >= 3:
                    pts = np.array([[int(px * w), int(py * h)] for px, py in poly], dtype=np.int32)
                    cv2.polylines(canvas, [pts], isClosed=True, color=zcolor, thickness=2, lineType=cv2.LINE_AA)
                    cv2.putText(
                        canvas,
                        ztitle,
                        (int(pts[0][0]) + 6, max(18, int(pts[0][1]) + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        zcolor,
                        1,
                        cv2.LINE_AA,
                    )

        admin_map = {result.track_id: result.is_admin for result in face_results}
        pose_map = {result.track_id: result for result in pose_results}
        placed_labels: list[tuple[int, int, int, int]] = []

        for track in tracks:
            x1, y1, x2, y2 = (int(v) for v in track.box)
            is_admin = admin_map.get(track.track_id, False)
            if track.label == "train":
                color = (216, 78, 29)  # Steel Blue (BGR)
            elif track.risk == "high":
                color = (38, 38, 220)  # Signal Red
            elif track.risk == "medium":
                color = (11, 158, 245)  # Amber
            elif is_admin or track.label == "elephant":
                color = (61, 168, 21)  # Emerald
            else:
                color = (140, 110, 40)

            cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

            if track.label == "train":
                speed_txt = f" {track.speed:.0f} km/h" if (track.speed or 0.0) >= 2.5 else ""
                state_txt = (track.behaviour or "detected").split()[0].title()
                label = f"Train | {state_txt}{speed_txt}"
            else:
                id_tag = format_display_id(track.elephant_id, track.track_id)
                species_txt = track.species if (track.species and track.species != track.label) else track.label.title()
                parts = [id_tag, species_txt]
                if track.behaviour and track.behaviour not in {"stationary", "unknown"}:
                    parts.append(track.behaviour.replace("_", " ").title())
                if track.zone:
                    parts.append(f"[{track.zone.replace('_', ' ')}]")
                if track.risk in {"high", "medium"}:
                    parts.append(f"RISK:{track.risk.upper()}")
                if is_admin:
                    parts.append("ADMIN")
                label = " | ".join(parts)

            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.5
            thick = 1
            (tw, th), baseline = cv2.getTextSize(label, font, scale, thick)
            pad_x, pad_y = 6, 4
            lw = tw + pad_x * 2
            lh = th + pad_y * 2 + baseline
            lx1 = max(2, min(w - lw - 2, x1))
            ly1 = max(2, y1 - lh - 2)

            # Shift vertically if this label pill overlaps any already-placed label pill
            for _ in range(8):
                lx2, ly2 = lx1 + lw, ly1 + lh
                overlap = any(
                    not (lx2 <= px1 or lx1 >= px2 or ly2 <= py1 or ly1 >= py2)
                    for px1, py1, px2, py2 in placed_labels
                )
                if not overlap:
                    break
                next_y = ly1 - lh - 3
                ly1 = next_y if next_y >= 2 else min(h - lh - 2, ly1 + lh + 3)

            lx2, ly2 = min(w - 2, lx1 + lw), min(h - 2, ly1 + lh)
            placed_labels.append((lx1, ly1, lx2, ly2))
            cv2.rectangle(canvas, (lx1, ly1), (lx2, ly2), color, -1)
            cv2.putText(
                canvas,
                label,
                (lx1 + pad_x, ly2 - pad_y - baseline + 1),
                font,
                scale,
                (255, 255, 255),
                thick,
                cv2.LINE_AA,
            )

            pose = pose_map.get(track.track_id)
            if pose is not None and pose.posture != "unknown":
                text = pose.posture if not pose.gesture else f"{pose.posture} {pose.gesture}"
                cv2.putText(canvas, text, (x1, min(h - 6, y2 + 18)), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

        # Compact industrial HUD bar at top-left
        elephants = sum(1 for t in tracks if t.label == "elephant")
        on_track = sum(1 for t in tracks if t.label == "elephant" and t.risk == "high")
        if self.railway is not None:
            t_state = self.railway.train_state.upper()
            t_spd = f" {self.railway.train_speed_kmh:.0f}km/h" if self.railway.train_speed_kmh >= 2.5 else ""
            r_lvl = self.railway.risk.upper()
            hud = f"ELEPHANTS: {elephants} | ON TRACK: {on_track} | TRAIN: {t_state}{t_spd} | RISK: {r_lvl}"
        else:
            hud = f"ELEPHANTS: {elephants} | TRACKS: {len(tracks)}"
        (hw, hh), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(canvas, (8, 8), (min(w - 8, 20 + hw), 32), (24, 30, 41), -1)
        cv2.putText(canvas, hud, (14, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (245, 248, 252), 1, cv2.LINE_AA)
        return canvas

    def get_state(self) -> State:
        """Return the latest State snapshot."""
        with self._lock:
            return self._state

    def get_events(self, since: float = 0.0, limit: int = 100) -> list[Event]:
        """Return events newer than since, oldest first, capped at limit."""
        with self._lock:
            events = [event for event in self._history if event.ts > since]
        return events[-limit:]

    def snapshot(self, annotated: bool = False) -> bytes | None:
        """Return the latest frame encoded as JPEG, or None if no frame yet."""
        with self._lock:
            frame = self._latest_annotated if annotated else self._latest
        if frame is None:
            return None
        ok, buffer = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        return buffer.tobytes()

    def frame_samples(
        self,
        count: int = 6,
        span_s: float = 6.0,
        annotated: bool = False,
    ) -> list[FrameSample]:
        """Return recent frames as JPEG base64 samples for temporal vision."""
        if count <= 0:
            return []
        with self._lock:
            history = list(self._frames)
        if not history:
            return []
        newest_ts = history[-1][0]
        window = [item for item in history if item[0] >= newest_ts - max(span_s, 0.0)]
        if not window:
            window = [history[-1]]
        if len(window) > count:
            if count == 1:
                window = [window[-1]]
            else:
                step = (len(window) - 1) / (count - 1)
                picks = sorted({int(round(index * step)) for index in range(count)})
                window = [window[index] for index in picks]
        quality = int(getattr(self.perception.jobs, "jpeg_quality", 85))
        samples: list[FrameSample] = []
        for ts, raw_frame, annotated_frame in window:
            frame = annotated_frame if annotated else raw_frame
            ok, buffer = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
            if not ok:
                continue
            height, width = frame.shape[:2]
            samples.append(
                FrameSample(
                    ts=ts,
                    image_base64=base64.b64encode(buffer.tobytes()).decode("ascii"),
                    width=width,
                    height=height,
                )
            )
        return samples

    @property
    def jobs(self) -> Any | None:
        """Return the offline job manager when one is attached."""
        return self._jobs

    def get_zones(self) -> dict[str, list[list[float]]]:
        """Return the current zones."""
        return self.events.zones

    def get_source(self) -> dict[str, Any]:
        """Return the current camera source settings."""
        camera = self.perception.camera
        return {
            "type": camera.type,
            "file": camera.file,
            "url": camera.url,
            "index": camera.index,
            "target_fps": camera.target_fps,
        }

    def set_source(self, source: dict[str, Any]) -> dict[str, Any]:
        """Switch the camera source at runtime and reset tracking state."""
        source_type = source.get("type")
        if source_type not in {"file", "rtsp", "mjpeg", "webcam"}:
            raise ValueError("source type must be file, rtsp, mjpeg, or webcam")
        update: dict[str, Any] = {"type": source_type}
        if source_type == "file":
            path = source.get("path") or source.get("file")
            if not path or not Path(path).is_file():
                raise ValueError("file not found")
            update["file"] = str(path)
            update["url"] = None
        elif source_type in {"rtsp", "mjpeg"}:
            url = source.get("url")
            if not url:
                raise ValueError("url is required for a live feed")
            update["url"] = str(url)
            update["file"] = None
        else:
            update["index"] = int(source.get("index", 0) or 0)
            update["file"] = None
        if source.get("target_fps"):
            update["target_fps"] = int(source["target_fps"])

        camera_cfg = self.perception.camera.model_copy(update=update)
        new_camera = create_camera(camera_cfg)
        new_tracker = create_tracker(self.perception.tracker, self.perception.detector)
        self.stop()
        with self._lock:
            self.perception.camera = camera_cfg
            self.camera = new_camera
            self.tracker = new_tracker
            self.events.reset()
            identity_reset = getattr(self.identity, "reset", None)
            if callable(identity_reset):
                identity_reset()
            depth_reset = getattr(self.depth, "reset", None)
            if callable(depth_reset):
                depth_reset()
            railway_reset = getattr(self.railway, "reset", None)
            if callable(railway_reset):
                railway_reset()
            face_reset = getattr(self.face, "reset", None)
            if callable(face_reset):
                face_reset()
            pose_reset = getattr(self.pose, "reset", None)
            if callable(pose_reset):
                pose_reset()
            behaviour_reset = getattr(self.behaviour, "reset", None)
            if callable(behaviour_reset):
                behaviour_reset()
            self._recent.clear()
            self._frames.clear()
            self._species.clear()
            self._last_ts = -1.0
            self._frames_processed = 0
            self._fps = FPSMeter(window=30)
            self._state = State(ts=time.time(), fps=0.0, latency_ms=0.0)
            self._latest = None
            self._latest_annotated = None
        self.start()
        LOGGER.info("camera source switched to %s", self.camera)
        return self.get_source()

    def set_zones(self, zones: dict[str, list[list[float]]]) -> dict[str, list[list[float]]]:
        """Replace the current zones."""
        self.events.set_zones(zones)
        return self.events.zones

    def evidence_file(self, name: str) -> Path | None:
        """Return a safe evidence image path by file name."""
        base = Path(self.events.evidence_dir)
        candidate = base / name
        if candidate.parent != base:
            return None
        if candidate.suffix.lower() not in {".jpg", ".jpeg"}:
            return None
        return candidate if candidate.is_file() else None

    def health(self) -> dict[str, Any]:
        """Return a compact health dict for the API."""
        with self._lock:
            state = self._state
            history = len(self._history)
        camera_health = self.camera.health() if hasattr(self.camera, "health") else {}
        connected = bool(camera_health.get("connected", True))
        jobs = self._jobs.list() if self._jobs is not None else []
        running = sum(1 for job in jobs if job.status == "running")
        queued = sum(1 for job in jobs if job.status == "queued")
        return {
            "status": "ok" if connected else "degraded",
            "fps": round(state.fps, 2),
            "uptime_s": round(time.time() - self._started, 1),
            "latency_ms": round(state.latency_ms, 2),
            "frames_processed": self._frames_processed,
            "tracks": len(state.tracks),
            "admin_present": state.admin_present,
            "events": history,
            "jobs": len(jobs),
            "jobs_running": running,
            "jobs_queued": queued,
            "classifier": self.classifier is not None,
            "classifier_calls": self._classifier_calls,
            "camera": camera_health,
        }

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                ok, frame, ts = self.camera.read()
            except Exception:
                LOGGER.exception("camera read failed")
                self._stop.wait(0.1)
                continue
            if not ok or frame is None:
                self._stop.wait(0.01)
                continue
            if ts == self._last_ts:
                self._stop.wait(0.005)
                continue
            self._last_ts = ts
            try:
                self.process(frame, ts)
            except Exception:
                LOGGER.exception("perception step failed")
                self._stop.wait(0.05)

    def start(self) -> None:
        """Start the background perception thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._started = time.time()
        self._thread = threading.Thread(target=self._run, name="perception", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop the loop and release the camera."""
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=5.0)
        close = getattr(self.camera, "close", None)
        if close is not None:
            close()

    def __enter__(self) -> "PerceptionPipeline":
        self.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop()

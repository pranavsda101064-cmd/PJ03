"""YuNet face detection plus SFace embeddings for admin recognition."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

from common.config import FaceConfig
from common.interfaces import FaceMatcher
from common.schemas import FaceResult

DEFAULT_EMBEDDINGS = Path("data/admin_faces/embeddings.npz")


def save_embeddings(path: str | Path, embeddings: np.ndarray, mean: np.ndarray | None = None) -> Path:
    """Save individual and averaged admin embeddings to an npz file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    stacked = np.asarray(embeddings, dtype=np.float32)
    if stacked.ndim == 1:
        stacked = stacked.reshape(1, -1)
    averaged = mean if mean is not None else stacked.mean(axis=0, keepdims=True)
    np.savez(target, embeddings=stacked, mean=np.asarray(averaged, dtype=np.float32))
    return target


class AdminFaceMatcher(FaceMatcher):
    """Detects faces in person boxes and matches them to enrolled admin embeddings."""

    def __init__(
        self,
        cfg: FaceConfig,
        embeddings_path: str | Path = DEFAULT_EMBEDDINGS,
        detector: Any | None = None,
        recognizer: Any | None = None,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        self.cfg = cfg
        self.embeddings_path = Path(embeddings_path)
        self._detector = detector or cv2.FaceDetectorYN.create(
            cfg.yunet_model, "", (320, 320), score_threshold, nms_threshold, top_k
        )
        self._recognizer = recognizer or cv2.FaceRecognizerSF.create(cfg.sface_model, "")
        self._embeddings: np.ndarray | None = None
        self._mean: np.ndarray | None = None
        self._frame_index = 0
        self._cache: dict[int, FaceResult] = {}
        self._consecutive: dict[int, int] = {}
        self._load()

    def _load(self) -> None:
        if not self.embeddings_path.is_file():
            return
        with np.load(self.embeddings_path) as data:
            if "embeddings" in data:
                embeddings = data["embeddings"].astype(np.float32)
                self._embeddings = embeddings.reshape(1, -1) if embeddings.ndim == 1 else embeddings
            if "mean" in data:
                mean = data["mean"].astype(np.float32)
                self._mean = mean.reshape(1, -1)

    @property
    def enrolled(self) -> bool:
        """Whether any admin embeddings are loaded."""
        return self._embeddings is not None and len(self._embeddings) > 0

    def reset(self) -> None:
        """Clear per track caches, used when the camera source changes."""
        self._cache.clear()
        self._consecutive.clear()
        self._frame_index = 0

    def set_enrollments(self, embeddings: np.ndarray, mean: np.ndarray | None = None) -> None:
        """Replace the admin embeddings in memory."""
        stacked = np.asarray(embeddings, dtype=np.float32)
        self._embeddings = stacked.reshape(1, -1) if stacked.ndim == 1 else stacked
        self._mean = np.asarray(mean, dtype=np.float32) if mean is not None else self._embeddings.mean(axis=0, keepdims=True)
        self._cache.clear()
        self._consecutive.clear()

    def enroll(self, image: np.ndarray) -> np.ndarray | None:
        """Return the embedding of the largest face in an image, or None."""
        aligned = self._largest_face(image)
        if aligned is None:
            return None
        return self._recognizer.feature(aligned).reshape(1, -1).astype(np.float32)

    def _largest_face(self, image: np.ndarray) -> np.ndarray | None:
        height, width = image.shape[:2]
        if height == 0 or width == 0:
            return None
        self._detector.setInputSize((width, height))
        _, faces = self._detector.detect(image)
        if faces is None or len(faces) == 0:
            return None
        areas = [float(face[2]) * float(face[3]) for face in faces]
        best = int(np.argmax(areas))
        return self._recognizer.alignCrop(image, faces[best])

    def _face_in_box(self, frame: np.ndarray, box: list[float]) -> np.ndarray | None:
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = (int(v) for v in box)
        x1 = max(0, min(x1, width - 1))
        y1 = max(0, min(y1, height - 1))
        x2 = max(x1 + 1, min(x2, width))
        y2 = max(y1 + 1, min(y2, height))
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        crop_h, crop_w = crop.shape[:2]
        self._detector.setInputSize((crop_w, crop_h))
        _, faces = self._detector.detect(crop)
        if faces is None or len(faces) == 0:
            return None
        areas = [float(face[2]) * float(face[3]) for face in faces]
        best = int(np.argmax(areas))
        return self._recognizer.alignCrop(crop, faces[best])

    def _score(self, feature: np.ndarray) -> float:
        if not self.enrolled:
            return 0.0
        assert self._embeddings is not None
        scores = [
            float(self._recognizer.match(feature, row.reshape(1, -1), cv2.FaceRecognizerSF_FR_COSINE))
            for row in self._embeddings
        ]
        return max(scores) if scores else 0.0

    def identify(
        self,
        frame: np.ndarray,
        person_boxes: list[tuple[int, list[float]]],
    ) -> list[FaceResult]:
        """Return admin match results for each tracked person box."""
        self._frame_index += 1
        results: list[FaceResult] = []
        every = max(self.cfg.check_every_n_frames, 1)
        for track_id, box in self._iter_boxes(person_boxes):
            cached = self._cache.get(track_id)
            if cached is not None and self._frame_index % every != 0:
                results.append(cached)
                continue
            aligned = self._face_in_box(frame, box)
            if aligned is None:
                self._consecutive[track_id] = 0
                result = FaceResult(track_id=track_id, is_admin=False, score=0.0)
            else:
                feature = self._recognizer.feature(aligned).reshape(1, -1).astype(np.float32)
                score = self._score(feature)
                if score >= self.cfg.threshold:
                    self._consecutive[track_id] = self._consecutive.get(track_id, 0) + 1
                else:
                    self._consecutive[track_id] = 0
                is_admin = self._consecutive.get(track_id, 0) >= max(self.cfg.consecutive_matches, 1)
                result = FaceResult(track_id=track_id, is_admin=is_admin, score=score)
            self._cache[track_id] = result
            results.append(result)
        return results

    def _iter_boxes(self, person_boxes: list[Any]) -> Iterator[tuple[int, list[float]]]:
        for index, item in enumerate(person_boxes):
            if hasattr(item, "box"):
                yield int(getattr(item, "track_id", index + 1)), [float(v) for v in item.box]
            elif (
                isinstance(item, (tuple, list))
                and len(item) == 2
                and isinstance(item[0], (int, np.integer))
                and isinstance(item[1], (list, tuple, np.ndarray))
            ):
                yield int(item[0]), [float(v) for v in item[1]]
            else:
                yield index + 1, [float(v) for v in item]

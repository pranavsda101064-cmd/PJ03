"""Tests for YuNet plus SFace admin matching."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from common.config import FaceConfig
from perception.face import AdminFaceMatcher, save_embeddings

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
YUNET = MODELS / "face_detection_yunet_2023mar.onnx"
SFACE = MODELS / "face_recognition_sface_2021dec.onnx"
LENA = ROOT / "tests" / "data" / "lena.jpg"
MESSI = ROOT / "tests" / "data" / "messi5.jpg"


def face_row() -> np.ndarray:
    return np.array([[10, 10, 40, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.99]], dtype=np.float32)


class FakeDetector:
    def __init__(self, faces: np.ndarray | None):
        self.faces = faces
        self.sizes: list[tuple] = []

    def setInputSize(self, size):
        self.sizes.append(tuple(size))

    def detect(self, image):
        if self.faces is None:
            return 0, None
        return len(self.faces), self.faces


class FakeRecognizer:
    def __init__(self, feature: np.ndarray):
        self.feature_value = np.asarray(feature, dtype=np.float32).reshape(1, -1)

    def alignCrop(self, image, face):
        return image

    def feature(self, aligned):
        return self.feature_value

    def match(self, first, second, kind):
        a = np.asarray(first, dtype=np.float32).reshape(-1)
        b = np.asarray(second, dtype=np.float32).reshape(-1)
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def make_matcher(tmp_path, feature, faces=None, consecutive=2, threshold=0.5):
    cfg = FaceConfig(
        yunet_model="unused",
        sface_model="unused",
        consecutive_matches=consecutive,
        threshold=threshold,
        check_every_n_frames=1,
    )
    return AdminFaceMatcher(
        cfg,
        embeddings_path=tmp_path / "none.npz",
        detector=FakeDetector(face_row() if faces is None else faces),
        recognizer=FakeRecognizer(feature),
    )


def test_requires_consecutive_matches(tmp_path):
    feature = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matcher = make_matcher(tmp_path, feature)
    matcher.set_enrollments(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    first = matcher.identify(frame, [(5, [0, 0, 50, 50])])
    second = matcher.identify(frame, [(5, [0, 0, 50, 50])])
    assert first[0].is_admin is False
    assert first[0].score > 0.99
    assert second[0].is_admin is True


def test_rejects_below_threshold(tmp_path):
    feature = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matcher = make_matcher(tmp_path, feature)
    matcher.set_enrollments(np.array([[0.0, 1.0, 0.0]], dtype=np.float32))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = matcher.identify(frame, [(1, [0, 0, 50, 50])])[0]
    assert result.is_admin is False
    assert result.score < 0.5


def test_no_face_is_unknown(tmp_path):
    feature = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matcher = make_matcher(tmp_path, feature, faces=None, consecutive=1)
    matcher._detector = FakeDetector(None)
    matcher.set_enrollments(np.array([[1.0, 0.0, 0.0]], dtype=np.float32))
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    result = matcher.identify(frame, [(1, [0, 0, 50, 50])])[0]
    assert result.is_admin is False
    assert result.score == 0.0


def test_embeddings_save_and_reload(tmp_path):
    path = tmp_path / "admin.npz"
    save_embeddings(path, np.array([[1.0, 0.0, 0.0], [0.9, 0.1, 0.0]], dtype=np.float32))
    feature = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    matcher = AdminFaceMatcher(
        FaceConfig(yunet_model="x", sface_model="y"),
        embeddings_path=path,
        detector=FakeDetector(face_row()),
        recognizer=FakeRecognizer(feature),
    )
    assert matcher.enrolled
    assert matcher._embeddings is not None and matcher._embeddings.shape == (2, 3)


NEEDS_MODELS = YUNET.is_file() and SFACE.is_file() and LENA.is_file() and MESSI.is_file()


@pytest.mark.skipif(not NEEDS_MODELS, reason="face models or sample images not present")
def test_real_models_admin_and_unknown(tmp_path):
    cfg = FaceConfig(
        yunet_model=str(YUNET),
        sface_model=str(SFACE),
        consecutive_matches=1,
        threshold=0.363,
        check_every_n_frames=1,
    )
    matcher = AdminFaceMatcher(cfg, embeddings_path=tmp_path / "admin.npz")
    lena = cv2.imread(str(LENA))
    feature = matcher.enroll(lena)
    assert feature is not None
    matcher.set_enrollments(feature)
    admin = matcher.identify(lena, [(1, [0, 0, lena.shape[1] - 1, lena.shape[0] - 1])])
    assert admin[0].is_admin is True
    assert admin[0].score > 0.9
    messi = cv2.imread(str(MESSI))
    unknown = matcher.identify(messi, [(2, [0, 0, messi.shape[1] - 1, messi.shape[0] - 1])])
    assert unknown[0].is_admin is False

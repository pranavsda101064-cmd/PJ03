"""Save uploaded media and convert images to looping video."""

from __future__ import annotations

from common.media import (
    IMAGE_SUFFIXES,
    MAX_UPLOAD_BYTES,
    UPLOADS,
    VIDEO_SUFFIXES,
    image_to_video,
    prepare_media,
    save_upload,
)

__all__ = [
    "IMAGE_SUFFIXES",
    "MAX_UPLOAD_BYTES",
    "UPLOADS",
    "VIDEO_SUFFIXES",
    "image_to_video",
    "prepare_media",
    "save_upload",
]

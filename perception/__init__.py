"""Perception node package. Enforces offline Ultralytics behavior at import time."""

import os

os.environ.setdefault("YOLO_OFFLINE", "1")

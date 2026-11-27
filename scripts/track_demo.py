"""Run YOLO plus ByteTrack over a video and save an annotated copy."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2

from common.config import load_perception
from common.timing import FPSMeter
from perception.camera import create_camera
from perception.tracker import create_tracker


def _fourcc(code: str) -> int:
    if hasattr(cv2, "VideoWriter_fourcc"):
        return cv2.VideoWriter_fourcc(*code)
    return cv2.VideoWriter.fourcc(*code)


def main(argv: list[str] | None = None) -> int:
    """Run the demo and write an annotated video."""
    parser = argparse.ArgumentParser(description="YOLO ByteTrack demo")
    parser.add_argument("--source", required=True)
    parser.add_argument("--out", default="data/evidence/track_demo.mp4")
    parser.add_argument("--max-seconds", type=float, default=0.0)
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args(argv)

    pcfg = load_perception()
    pcfg.camera.type = "file"
    pcfg.camera.file = args.source
    cam = create_camera(pcfg.camera)
    tracker = create_tracker(pcfg.tracker, pcfg.detector)
    meter = FPSMeter()
    writer = None
    seen_ids: set[int] = set()
    frames = 0
    started = time.time()
    last_ts = -1.0
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        while True:
            ok, frame, ts = cam.read()
            if not ok or frame is None:
                if time.time() - started > 5.0:
                    break
                time.sleep(0.01)
                continue
            if ts == last_ts:
                time.sleep(0.005)
                continue
            last_ts = ts
            tracks = tracker.update([], frame)
            annotated = frame.copy()
            for track in tracks:
                x1, y1, x2, y2 = (int(v) for v in track.box)
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated,
                    f"{track.label}:{track.track_id}",
                    (x1, max(0, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    1,
                )
                seen_ids.add(track.track_id)
            if writer is None:
                height, width = annotated.shape[:2]
                writer = cv2.VideoWriter(str(out_path), _fourcc("mp4v"), 30.0, (width, height))
            writer.write(annotated)
            frames += 1
            fps = meter.tick()
            if frames % 30 == 0:
                print(f"frames={frames} fps={fps:.1f} unique_ids={len(seen_ids)}")
            if args.max_seconds and time.time() - started >= args.max_seconds:
                break
            if args.max_frames and frames >= args.max_frames:
                break
    finally:
        cam.close()
        if writer is not None:
            writer.release()
    print(f"saved={out_path} frames={frames} unique_ids={len(seen_ids)} fps={meter.fps:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

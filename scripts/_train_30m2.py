from pathlib import Path
from ultralytics import YOLO
root = Path(r"D:\Hackthon\pj03")
src = root / "runs/detect/elephant_crossing_30m/weights/last.pt"
if not src.exists():
    src = root / "models/elephant_crossing_best.pt"
model = YOLO(str(src))
model.train(
    data=str(root / "data/datasets/elephant_crossing/data.yaml"),
    imgsz=512,
    batch=4,
    epochs=30,
    device=0,
    workers=0,
    project=str(root / "runs/detect"),
    name="elephant_crossing_30m2",
    exist_ok=True,
    patience=10,
    amp=True,
    cache=False,
    save=True,
    save_period=1,
    plots=False,
    val=True,
)

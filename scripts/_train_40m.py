from ultralytics import YOLO
model = YOLO("runs/detect/runs/detect/elephant_crossing/weights/last.pt")
model.train(
    data="data/datasets/elephant_crossing/data.yaml",
    imgsz=512,
    batch=4,
    epochs=40,
    device=0,
    workers=0,
    project="runs/detect",
    name="elephant_crossing_40m",
    exist_ok=True,
    patience=10,
    amp=True,
    cache=False,
    save=True,
    save_period=1,
    plots=False,
    val=True,
)

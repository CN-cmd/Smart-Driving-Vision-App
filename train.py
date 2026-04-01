from ultralytics import YOLO

# Load pretrained model
model = YOLO("yolov8n.pt")

# Train (light training)
model.train(
    data="data/kitti/kitti.yaml",
    epochs=5,
    imgsz=640
)
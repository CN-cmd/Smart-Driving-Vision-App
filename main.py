from ultralytics import YOLO
import cv2
import os
import time
import random
import torch
import numpy as np

# ===============================
# LOAD YOLO MODEL
# ===============================
yolo_model = YOLO("models/best.pt")

# ===============================
# LOAD DEPTH MODEL (MiDaS)
# ===============================
midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
midas.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
midas.to(device)

# Load transforms
midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
transform = midas_transforms.small_transform

# ===============================
# DATA PATH
# ===============================
folder = "data/kitti/images/train/"
files = os.listdir(folder)

# Select subset
sample_files = random.sample(files, 30)

# ===============================
# METRICS
# ===============================
total_time = 0
total_images = 0
total_objects = 0

os.makedirs("outputs", exist_ok=True)

# ===============================
# PROCESS IMAGES
# ===============================
for file in sample_files:

    path = os.path.join(folder, file)
    img = cv2.imread(path)

    if img is None:
        continue

    # ---------------------------
    # YOLO DETECTION
    # ---------------------------
    start = time.time()
    results = yolo_model(img)
    end = time.time()

    inference_time = end - start

    # ---------------------------
    # DEPTH ESTIMATION
    # ---------------------------
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    input_batch = transform(img_rgb).to(device)

    with torch.no_grad():
        depth = midas(input_batch)
        depth = torch.nn.functional.interpolate(
            depth.unsqueeze(1),
            size=img.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()

    depth_map = depth.cpu().numpy()

    # Normalize depth for visualization
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    # ---------------------------
    # PROCESS DETECTIONS
    # ---------------------------
    num_objects = len(results[0].boxes)

    total_time += inference_time
    total_images += 1
    total_objects += num_objects

    print(f"{file} processed in {inference_time:.3f} seconds")
    print(f"Objects detected: {num_objects}")

    # ---------------------------
    # ADD DISTANCE ESTIMATION
    # ---------------------------
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Clip values to image size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

        if x2 > x1 and y2 > y1:
            obj_depth = depth_map[y1:y2, x1:x2].mean()

            print(f"  → Estimated distance: {obj_depth:.2f}")

    print()

    # ---------------------------
    # SAVE OUTPUT IMAGE
    # ---------------------------
    results[0].save(filename=f"outputs/{file}")

# ===============================
# FINAL RESULTS
# ===============================
print("\n====== FINAL RESULTS ======")
print(f"Total images processed: {total_images}")

if total_images > 0:
    print(f"Average inference time: {total_time / total_images:.3f} seconds")
    print(f"Average objects detected: {total_objects / total_images:.2f}")
else:
    print("No images processed.")
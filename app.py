import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
import torch
import time
from collections import Counter

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(page_title="Smart Driving Vision App", layout="wide")

st.title("🚗 Smart Driving Vision App")
st.markdown("### AI-Based Object Detection, Depth Estimation & Spatial Analysis")

# ===============================
# SIDEBAR CONTROLS
# ===============================
st.sidebar.header("⚙️ Settings")

conf_threshold = st.sidebar.slider("Confidence Threshold", 0.0, 1.0, 0.3)
show_depth = st.sidebar.checkbox("Show Depth Map", value=True)

# ===============================
# LOAD MODELS
# ===============================
@st.cache_resource
def load_models():
    yolo = YOLO("models/best.pt")

    midas = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
    midas.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    midas.to(device)

    transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
    transform = transforms.small_transform

    return yolo, midas, transform, device


yolo_model, midas, transform, device = load_models()

# ===============================
# FILE UPLOAD
# ===============================
uploaded_file = st.file_uploader("📤 Upload Image", type=["jpg", "png"])

if uploaded_file is not None:

    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, 1)

    st.subheader("📷 Original Image")
    st.image(img, channels="BGR", use_container_width=True)

    # ===============================
    # OBJECT DETECTION
    # ===============================
    start = time.time()
    results = yolo_model(img, conf=conf_threshold)
    end = time.time()

    inference_time = end - start
    result_img = results[0].plot()

    # ===============================
    # DEPTH ESTIMATION
    # ===============================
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
    depth_map = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())

    # 🔥 Enhanced visualization (color map)
    depth_visual = cv2.applyColorMap(
        (depth_map * 255).astype(np.uint8),
        cv2.COLORMAP_INFERNO
    )

    # ===============================
    # DISPLAY RESULTS
    # ===============================
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🚧 Detected Objects")
        st.image(result_img, channels="BGR", use_container_width=True)

    with col2:
        if show_depth:
            st.subheader("🌍 Depth Map (Enhanced)")
            st.image(depth_visual, use_container_width=True)

    # ===============================
    # METRICS
    # ===============================
    st.subheader("📊 Performance Metrics")

    st.write(f"⏱ Inference Time: {inference_time:.3f} seconds")
    st.write(f"📦 Total Objects Detected: {len(results[0].boxes)}")

    # ===============================
    # OBJECT SUMMARY
    # ===============================
    labels = [yolo_model.names[int(box.cls[0])] for box in results[0].boxes]
    counts = Counter(labels)

    st.subheader("📋 Object Summary")

    if counts:
        for obj, count in counts.items():
            st.write(f"{obj}: {count}")
    else:
        st.write("No objects detected.")

    # ===============================
    # DISTANCE ESTIMATION (UPGRADED)
    # ===============================
    st.subheader("📏 Estimated Distances & Spatial Awareness")

    if len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            label = yolo_model.names[cls_id]
            conf = float(box.conf[0])

            x1, y1, x2, y2 = map(int, box.xyxy[0])

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(img.shape[1], x2), min(img.shape[0], y2)

            if x2 > x1 and y2 > y1:
                obj_depth = depth_map[y1:y2, x1:x2].mean()

                # ===============================
                # NEW: Distance Categorisation
                # ===============================
                if obj_depth < 0.3:
                    distance_label = "Near"
                elif obj_depth < 0.6:
                    distance_label = "Medium"
                else:
                    distance_label = "Far"

                # ===============================
                # NEW: Confidence Warning
                # ===============================
                if conf < 0.5:
                    st.warning(f"⚠️ Low confidence detection: {label} ({conf:.2f})")

                # ===============================
                # DISPLAY RESULT
                # ===============================
                st.write(
                    f"🚧 {label} ({conf:.2f}) → Distance: {obj_depth:.2f} ({distance_label})"
                )

    else:
        st.write("No distance data available.")

    # ===============================
    # EXTRA: SYSTEM INSIGHT 
    # ===============================
    st.subheader("🧠 System Insight")

    st.info(
        "This system combines YOLOv8 object detection with MiDaS depth estimation to provide "
        "relative spatial awareness. Note that distances are approximate and represent relative depth "
        "rather than exact real-world measurements."
    )
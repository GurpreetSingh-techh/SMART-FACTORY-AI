import os
import cv2
import streamlit as st
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "MobileGuard", "mobileguard_best.pt")


@st.cache_resource
def load_mobileguard_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return YOLO(MODEL_PATH)


def inspect_mobile(image, conf=0.25):

    model = load_mobileguard_model()

    # Convert PIL RGB image to OpenCV BGR
    image_rgb = np.array(image.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Segmentation prediction
    results = model.predict(
        source=image_bgr,
        conf=conf,
        imgsz=800,
        verbose=False
    )

    result = results[0]

    # Draw segmentation masks and boxes
    output_image = result.plot(
        boxes=True,
        masks=True,
        line_width=2
    )

    output_image = cv2.cvtColor(
        output_image,
        cv2.COLOR_BGR2RGB
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "Defect": model.names[class_id],
            "Confidence (%)": round(confidence * 100, 2)
        })

    return output_image, detections
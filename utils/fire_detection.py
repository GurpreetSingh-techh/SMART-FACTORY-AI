import os
import cv2
import streamlit as st
import numpy as np
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "FireGuard", "fireguard_best.pt")


@st.cache_resource
def load_fireguard_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    return YOLO(MODEL_PATH)


def detect_fire(image, conf=0.25):

    model = load_fireguard_model()

    # Convert PIL RGB image to OpenCV BGR
    image_rgb = np.array(image.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # Prediction
    results = model.predict(
        source=image_bgr,
        conf=conf,
        imgsz=640,
        verbose=False
    )

    result = results[0]

    # Generate annotated image
    output_image = result.plot()
    output_image = cv2.cvtColor(
        output_image,
        cv2.COLOR_BGR2RGB
    )

    detections = []

    for box in result.boxes:

        class_id = int(box.cls[0])
        confidence = float(box.conf[0])

        detections.append({
            "Class": model.names[class_id],
            "Confidence (%)": round(confidence * 100, 2)
        })

    return output_image, detections


def detect_fire_video(input_path, output_path, conf=0.25):

    model = load_fireguard_model()

    video = cv2.VideoCapture(input_path)

    if not video.isOpened():
        raise ValueError("Unable to open uploaded video.")

    fps = video.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25

    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        output_path,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height)
    )

    if not writer.isOpened():
        video.release()
        raise ValueError("Unable to create processed video.")

    fire_count = 0
    smoke_count = 0
    frames_processed = 0

    try:

        while True:

            success, frame = video.read()

            if not success:
                break

            results = model.predict(
                source=frame,
                conf=conf,
                imgsz=640,
                verbose=False
            )

            result = results[0]

            writer.write(result.plot())

            frames_processed += 1

            for box in result.boxes:

                class_id = int(box.cls[0])
                class_name = model.names[class_id].lower()

                if class_name == "fire":
                    fire_count += 1

                elif class_name == "smoke":
                    smoke_count += 1

    finally:

        video.release()
        writer.release()

    return {
        "Fire detections": fire_count,
        "Smoke detections": smoke_count,
        "Frames processed": frames_processed
    }
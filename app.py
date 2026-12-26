import streamlit as st
import pandas as pd
import plotly.express as px
import numpy as np
import io
import os
import tempfile
import textwrap

from PIL import Image
from utils.fire_detection import detect_fire, detect_fire_video
from utils.mobile_inspection import inspect_mobile


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="SmartFactory AI | Industrial Intelligence",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# HTML RENDERING HELPER
# Fixes indented HTML being displayed as code
# =========================================================

def render_html(content):
    st.html(textwrap.dedent(content).strip())


# =========================================================
# PROFESSIONAL DESIGN
# =========================================================

render_html("""
<style>

@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800;900&display=swap');

:root {
    --background: #07111f;
    --surface: #101e30;
    --surface2: #14263b;
    --border: #243b53;
    --cyan: #22d3ee;
    --blue: #38bdf8;
    --text: #f1f5f9;
    --muted: #94a3b8;
}

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--text);
}

header[data-testid="stHeader"] {
    background: transparent;
}

section[data-testid="stSidebar"] {
    background: #091525;
    border-right: 1px solid var(--border);
}

section[data-testid="stSidebar"] * {
    color: #e2e8f0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

#MainMenu, footer {
    visibility: hidden;
}

/* HERO */

.hero {
    position: relative;
    overflow: hidden;
    padding: 65px 45px;
    border-radius: 22px;
    margin-bottom: 30px;
    background:
        linear-gradient(
            90deg,
            rgba(5, 15, 29, 0.97),
            rgba(7, 35, 57, 0.82),
            rgba(7, 35, 57, 0.48)
        ),
        url("https://images.unsplash.com/photo-1581091226825-a6a2a5aee158?auto=format&fit=crop&w=1800&q=85");
    background-size: cover;
    background-position: center;
    border: 1px solid #24506b;
}

.hero-label {
    color: var(--cyan);
    font-size: 12px;
    font-weight: 800;
    letter-spacing: 3px;
    text-transform: uppercase;
}

.hero h1 {
    font-size: clamp(34px, 5vw, 58px);
    font-weight: 900;
    color: white;
    line-height: 1.1;
    margin-top: 15px;
    margin-bottom: 15px;
}

.hero p {
    font-size: 16px;
    color: #cbd5e1;
    max-width: 650px;
    line-height: 1.8;
}

/* MODULE HEADER */

.module-header {
    padding: 32px;
    border-radius: 18px;
    background: linear-gradient(110deg, #10283e, #123b50);
    border: 1px solid #24516b;
    margin-bottom: 25px;
}

.module-header h1 {
    font-size: 34px;
    font-weight: 900;
    color: white;
}

.module-header p {
    color: #cbd5e1;
    font-size: 15px;
}

/* STATUS */

.status-pill {
    display: inline-block;
    padding: 7px 13px;
    border-radius: 30px;
    color: #6ee7b7;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(16, 185, 129, 0.35);
    font-size: 12px;
    font-weight: 700;
}

/* CARDS */

.info-card {
    background: linear-gradient(145deg, #14263b, #0e1b2d);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 24px;
    min-height: 160px;
    margin-bottom: 15px;
}

.info-card h3 {
    color: #7dd3fc;
    font-size: 19px;
    font-weight: 800;
}

.info-card p {
    color: #b6c5d6;
    line-height: 1.7;
    font-size: 14px;
}

.stat-card {
    background: #101e30;
    border: 1px solid #243b53;
    border-radius: 15px;
    padding: 20px;
    min-height: 115px;
    margin-bottom: 12px;
}

.stat-label {
    color: #94a3b8;
    font-size: 12px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 1px;
}

.stat-value {
    color: #38bdf8;
    font-size: 29px;
    font-weight: 900;
    margin-top: 8px;
}

.stat-description {
    color: #64748b;
    font-size: 12px;
    margin-top: 5px;
}

/* SECTION HEADINGS */

.section-heading {
    color: #e2e8f0;
    font-size: 25px;
    font-weight: 800;
    margin-top: 28px;
    margin-bottom: 18px;
}

.section-subtitle {
    color: var(--muted);
    font-size: 14px;
    margin-top: -12px;
    margin-bottom: 22px;
}

/* BUTTONS */

div.stButton > button {
    background: linear-gradient(90deg, #0284c7, #0891b2);
    color: white;
    border: none;
    border-radius: 9px;
    padding: 11px 22px;
    font-weight: 800;
    min-height: 43px;
}

div.stButton > button:hover {
    background: linear-gradient(90deg, #0369a1, #0e7490);
    color: white;
    border: none;
}

.stDownloadButton button {
    background: #0f766e;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
}

/* METRICS */

div[data-testid="stMetric"] {
    background: #101e30;
    border: 1px solid #243b53;
    padding: 15px;
    border-radius: 13px;
}

div[data-testid="stMetricLabel"] {
    color: #94a3b8;
}

div[data-testid="stMetricValue"] {
    color: #38bdf8;
}

/* FOOTER */

.footer {
    border-top: 1px solid #243b53;
    padding-top: 20px;
    margin-top: 50px;
    color: #64748b;
    text-align: center;
    font-size: 12px;
}

</style>
""")


# =========================================================
# SESSION STATE
# =========================================================

defaults = {
    "fire_inspections": 0,
    "mobile_inspections": 0,
    "total_fire_detections": 0,
    "total_smoke_detections": 0,
    "total_mobile_defects": 0,
    "navigation": "Overview"
}

for key, value in defaults.items():
    if key not in st.session_state:
        st.session_state[key] = value


# =========================================================
# NAVIGATION CALLBACK
# =========================================================

def go_to(page):
    st.session_state.navigation = page


# =========================================================
# CHART THEME
# =========================================================

def style_chart(fig):

    fig.update_layout(
        paper_bgcolor="#101e30",
        plot_bgcolor="#101e30",
        font_color="#e2e8f0",
        margin=dict(l=20, r=20, t=40, b=20),
        legend=dict(bgcolor="rgba(0,0,0,0)")
    )

    fig.update_xaxes(gridcolor="#243b53")
    fig.update_yaxes(gridcolor="#243b53")

    return fig


# =========================================================
# SIDEBAR
# =========================================================

with st.sidebar:

    render_html("""
    <div style="padding:12px 0 20px 0;">
        <div style="font-size:31px;">🏭</div>
        <div style="font-size:21px;font-weight:900;color:white;">
            SMARTFACTORY <span style="color:#22d3ee;">AI</span>
        </div>
        <div style="font-size:10px;letter-spacing:2px;color:#94a3b8;">
            INDUSTRIAL INTELLIGENCE
        </div>
    </div>
    """)

    st.markdown("---")

    st.markdown("### PLATFORM NAVIGATION")

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "FireGuard AI",
            "MobileGuard AI",
            "AI Analytics",
            "About System"
        ],
        key="navigation",
        label_visibility="collapsed"
    )

    st.markdown("---")

    st.markdown("### SYSTEM MODULES")

    render_html("""
    <div style="padding:9px 0;">
        <span style="color:#6ee7b7;">●</span>
        <span> FireGuard AI</span>
        <div style="font-size:11px;color:#64748b;margin-left:16px;">
            Fire & Smoke Detection
        </div>
    </div>

    <div style="padding:9px 0;">
        <span style="color:#6ee7b7;">●</span>
        <span> MobileGuard AI</span>
        <div style="font-size:11px;color:#64748b;margin-left:16px;">
            Visual Defect Inspection
        </div>
    </div>
    """)

    st.markdown("---")

    st.caption("POWERED BY YOLO26")
    st.caption("Computer Vision | Deep Learning")
    st.caption("SMARTFACTORY AI © 2026")


# =========================================================
# OVERVIEW
# =========================================================

if page == "Overview":

    render_html("""
    <div class="hero">
        <div class="hero-label">
            NEXT GENERATION INDUSTRIAL INTELLIGENCE
        </div>

        <h1>
            SMARTFACTORY<br>
            <span style="color:#22d3ee;">AI PLATFORM</span>
        </h1>

        <p>
            Intelligent Industrial Safety & Visual Quality Inspection.
            Detect operational risks, identify surface defects and
            transform industrial inspection with artificial intelligence.
        </p>

        <div class="status-pill">
            ● AI MODULES AVAILABLE
        </div>
    </div>
    """)

    render_html("""
    <div class="section-heading">Platform Overview</div>
    <div class="section-subtitle">
        Monitor inspection activity and AI system information.
    </div>
    """)

    c1, c2, c3, c4 = st.columns(4)

    cards = [
        ("AI Modules", "02", "Integrated systems"),
        ("Detection Classes", "05", "Trained risk and defect classes"),
        ("Fire Inspections", str(st.session_state.fire_inspections), "Current session"),
        ("Mobile Inspections", str(st.session_state.mobile_inspections), "Current session")
    ]

    for col, card in zip([c1, c2, c3, c4], cards):
        with col:
            render_html(f"""
            <div class="stat-card">
                <div class="stat-label">{card[0]}</div>
                <div class="stat-value">{card[1]}</div>
                <div class="stat-description">{card[2]}</div>
            </div>
            """)

    render_html("""
    <div class="section-heading">
        Intelligent Inspection Systems
    </div>
    """)

    col1, col2 = st.columns(2)

    with col1:

        st.image(
            "https://images.unsplash.com/photo-1567789884554-0b844b597180?auto=format&fit=crop&w=1000&q=80",
            use_container_width=True
        )

        render_html("""
        <div class="info-card">
            <h3>🔥 FIREGUARD AI</h3>
            <p>
                AI-based industrial fire and smoke detection.
                Analyze images and videos to identify potential
                fire-related hazards.
            </p>
            <p><b>Classes:</b> Fire | Smoke</p>
            <span class="status-pill">SYSTEM AVAILABLE</span>
        </div>
        """)

        st.button(
            "OPEN FIREGUARD AI",
            use_container_width=True,
            on_click=go_to,
            args=("FireGuard AI",)
        )

    with col2:

        st.image(
            "https://images.unsplash.com/photo-1512499617640-c74ae3a79d37?auto=format&fit=crop&w=1000&q=80",
            use_container_width=True
        )

        render_html("""
        <div class="info-card">
            <h3>📱 MOBILEGUARD AI</h3>
            <p>
                AI-based mobile phone surface inspection.
                Identify and segment visible scratches,
                oil marks and stains.
            </p>
            <p><b>Classes:</b> Scratch | Oil | Stain</p>
            <span class="status-pill">SYSTEM AVAILABLE</span>
        </div>
        """)

        st.button(
            "OPEN MOBILEGUARD AI",
            use_container_width=True,
            on_click=go_to,
            args=("MobileGuard AI",)
        )

    render_html("""
    <div class="section-heading">Our Technology</div>
    """)

    a, b, c = st.columns(3)

    with a:
        render_html("""
        <div class="info-card">
            <h3>01 / COMPUTER VISION</h3>
            <p>Automated visual analysis using trained AI models.</p>
        </div>
        """)

    with b:
        render_html("""
        <div class="info-card">
            <h3>02 / DEEP LEARNING</h3>
            <p>YOLO26-based object detection and segmentation.</p>
        </div>
        """)

    with c:
        render_html("""
        <div class="info-card">
            <h3>03 / SMART INSPECTION</h3>
            <p>Visual evidence, detection results and confidence scores.</p>
        </div>
        """)


# =========================================================
# FIREGUARD AI
# =========================================================

elif page == "FireGuard AI":

    render_html("""
    <div class="module-header">
        <div class="hero-label">INDUSTRIAL SAFETY INTELLIGENCE</div>
        <h1>🔥 FIREGUARD AI</h1>
        <p>
            AI-powered fire and smoke detection for visual
            industrial safety inspection.
        </p>
        <span class="status-pill">● MODEL AVAILABLE</span>
    </div>
    """)

    render_html("""
    <div class="section-heading">
        Fire & Smoke Inspection Workspace
    </div>
    """)

    mode = st.radio(
        "Inspection Type",
        ["Image Inspection", "Video Inspection"],
        horizontal=True
    )

    confidence = st.slider(
        "Detection Confidence Threshold",
        0.10, 0.90, 0.25, 0.05
    )

    st.markdown("---")

    if mode == "Image Inspection":

        uploaded_file = st.file_uploader(
            "Upload an industrial image",
            type=["jpg", "jpeg", "png"],
            key="fire_image"
        )

        if uploaded_file:

            image = Image.open(uploaded_file).convert("RGB")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Input Image")
                st.image(image, use_container_width=True)

            with col2:

                st.markdown("### Inspection Configuration")

                st.info(
                    "The AI model will inspect the uploaded image "
                    "for visible fire and smoke."
                )

                st.write("Detection resolution: 640")
                st.write(f"Confidence threshold: {confidence:.2f}")

                if st.button(
                    "RUN FIREGUARD INSPECTION",
                    use_container_width=True
                ):

                    try:

                        with st.spinner("Analyzing image..."):

                            output_image, detections = detect_fire(
                                image,
                                conf=confidence
                            )

                        st.session_state.fire_inspections += 1

                        st.session_state.total_fire_detections += sum(
                            1 for d in detections
                            if d["Class"].lower() == "fire"
                        )

                        st.session_state.total_smoke_detections += sum(
                            1 for d in detections
                            if d["Class"].lower() == "smoke"
                        )

                        st.session_state.fire_output = output_image
                        st.session_state.fire_results = detections

                        st.success("Inspection completed.")

                    except Exception as e:
                        st.error(f"Inspection failed: {e}")

            if "fire_output" in st.session_state:

                st.markdown("---")
                st.markdown("### AI Inspection Output")

                st.image(
                    st.session_state.fire_output,
                    use_container_width=True
                )

                detections = st.session_state.fire_results

                if detections:

                    st.markdown("### Detection Report")

                    st.dataframe(
                        pd.DataFrame(detections),
                        use_container_width=True,
                        hide_index=True
                    )

                    fire_total = sum(
                        1 for d in detections
                        if d["Class"].lower() == "fire"
                    )

                    smoke_total = sum(
                        1 for d in detections
                        if d["Class"].lower() == "smoke"
                    )

                    m1, m2 = st.columns(2)

                    m1.metric("Fire Detections", fire_total)
                    m2.metric("Smoke Detections", smoke_total)

                    st.warning(
                        "Potential hazards were detected. Verify the "
                        "result and follow industrial safety procedures."
                    )

                else:

                    st.success(
                        "No trained fire or smoke categories detected."
                    )

                image_buffer = io.BytesIO()

                Image.fromarray(
                    st.session_state.fire_output
                ).save(image_buffer, format="PNG")

                st.download_button(
                    "DOWNLOAD INSPECTION IMAGE",
                    data=image_buffer.getvalue(),
                    file_name="FireGuard_Inspection.png",
                    mime="image/png"
                )

    else:

        uploaded_video = st.file_uploader(
            "Upload an industrial video",
            type=["mp4", "avi", "mov", "mkv"],
            key="fire_video"
        )

        if uploaded_video:

            st.video(uploaded_video)

            st.info(
                "Video processing time depends on video duration, "
                "resolution and available computing resources."
            )

            if st.button(
                "RUN VIDEO INSPECTION",
                use_container_width=True
            ):

                try:

                    with tempfile.TemporaryDirectory() as temp_dir:

                        input_path = os.path.join(
                            temp_dir, "input_video.mp4"
                        )

                        output_path = os.path.join(
                            temp_dir, "processed_video.mp4"
                        )

                        with open(input_path, "wb") as f:
                            f.write(uploaded_video.getbuffer())

                        with st.spinner(
                            "FireGuard AI is processing video frames..."
                        ):

                            stats = detect_fire_video(
                                input_path,
                                output_path,
                                conf=confidence
                            )

                        with open(output_path, "rb") as f:
                            video_bytes = f.read()

                    st.success("Video inspection completed.")

                    st.markdown("### Inspection Statistics")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Fire Detections", stats["Fire detections"])
                    c2.metric("Smoke Detections", stats["Smoke detections"])
                    c3.metric("Frames Processed", stats["Frames processed"])

                    st.markdown("### Processed Video")

                    st.video(video_bytes)

                    st.download_button(
                        "DOWNLOAD PROCESSED VIDEO",
                        data=video_bytes,
                        file_name="FireGuard_Processed.mp4",
                        mime="video/mp4"
                    )

                    st.session_state.fire_inspections += 1

                    st.session_state.total_fire_detections += (
                        stats["Fire detections"]
                    )

                    st.session_state.total_smoke_detections += (
                        stats["Smoke detections"]
                    )

                    st.caption(
                        "Detection totals count detected instances across "
                        "frames, not unique incidents."
                    )

                except Exception as e:
                    st.error(f"Video processing failed: {e}")


# =========================================================
# MOBILEGUARD AI
# =========================================================

elif page == "MobileGuard AI":

    render_html("""
    <div class="module-header">
        <div class="hero-label">VISUAL QUALITY INTELLIGENCE</div>
        <h1>📱 MOBILEGUARD AI</h1>
        <p>
            AI-powered mobile phone surface inspection using
            object detection and defect segmentation.
        </p>
        <span class="status-pill">● MODEL AVAILABLE</span>
    </div>
    """)

    render_html("""
    <div class="section-heading">Mobile Inspection Workspace</div>

    <div class="info-card">
        <h3>SUPPORTED DEFECT CATEGORIES</h3>
        <p>
            🔴 Scratch Detection &nbsp;&nbsp;
            🟠 Oil Mark Detection &nbsp;&nbsp;
            🟡 Stain Detection
        </p>
        <p>
            The segmentation model highlights detected defect regions
            on the uploaded mobile phone image.
        </p>
    </div>
    """)

    confidence = st.slider(
        "Segmentation Confidence Threshold",
        0.10, 0.90, 0.25, 0.05,
        key="mobile_conf"
    )

    uploaded_image = st.file_uploader(
        "Upload a mobile phone image",
        type=["jpg", "jpeg", "png"],
        key="mobile_image"
    )

    if uploaded_image:

        image = Image.open(uploaded_image).convert("RGB")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### Original Image")
            st.image(image, use_container_width=True)

        with col2:

            st.markdown("### Inspection Configuration")

            st.info(
                "MobileGuard will inspect the image for scratches, "
                "oil marks and stains."
            )

            st.write("Model: YOLO26n Segmentation")
            st.write("Inference resolution: 800")

            if st.button(
                "RUN MOBILE INSPECTION",
                use_container_width=True
            ):

                try:

                    with st.spinner(
                        "MobileGuard AI analyzing surface defects..."
                    ):

                        output_image, detections = inspect_mobile(
                            image,
                            conf=confidence
                        )

                    st.session_state.mobile_inspections += 1

                    st.session_state.total_mobile_defects += len(
                        detections
                    )

                    st.session_state.mobile_output = output_image
                    st.session_state.mobile_results = detections

                    st.success("Mobile inspection completed.")

                except Exception as e:
                    st.error(f"Inspection failed: {e}")

        if "mobile_output" in st.session_state:

            st.markdown("---")
            st.markdown("### Segmentation Output")

            st.image(
                st.session_state.mobile_output,
                use_container_width=True
            )

            detections = st.session_state.mobile_results

            if detections:

                st.markdown("### Defect Inspection Report")

                st.dataframe(
                    pd.DataFrame(detections),
                    use_container_width=True,
                    hide_index=True
                )

                defect_counts = {}

                for detection in detections:

                    name = detection["Defect"]

                    defect_counts[name] = (
                        defect_counts.get(name, 0) + 1
                    )

                chart = px.bar(
                    x=list(defect_counts.keys()),
                    y=list(defect_counts.values()),
                    labels={
                        "x": "Defect Category",
                        "y": "Detections"
                    },
                    text=list(defect_counts.values())
                )

                chart = style_chart(chart)

                st.plotly_chart(
                    chart,
                    use_container_width=True
                )

                st.warning(
                    f"{len(detections)} defect detection(s) found. "
                    "Review the highlighted regions."
                )

            else:

                st.success(
                    "No trained defect categories were detected."
                )

                st.info(
                    "The model detects scratches, oil and stains. "
                    "It does not contain a separate good/normal class. "
                    "No detection does not guarantee the phone is defect-free."
                )

            st.caption(
                "Results depend on image quality, lighting, camera "
                "conditions and similarity to training data."
            )

            image_buffer = io.BytesIO()

            Image.fromarray(
                st.session_state.mobile_output
            ).save(image_buffer, format="PNG")

            st.download_button(
                "DOWNLOAD INSPECTION IMAGE",
                data=image_buffer.getvalue(),
                file_name="MobileGuard_Inspection.png",
                mime="image/png"
            )


# =========================================================
# AI ANALYTICS
# =========================================================

elif page == "AI Analytics":

    render_html("""
    <div class="module-header">
        <div class="hero-label">MODEL PERFORMANCE & SYSTEM MONITORING</div>
        <h1>📊 AI ANALYTICS</h1>
        <p>
            Model evaluation metrics and current-session inspection activity.
        </p>
    </div>
    """)

    st.markdown("### MobileGuard Model Evaluation")

    st.caption(
        "Metrics from the trained model's held-out test evaluation."
    )

    metrics_df = pd.DataFrame({
        "Metric": [
            "Box Precision",
            "Box Recall",
            "Box mAP50",
            "Box mAP50-95",
            "Mask Precision",
            "Mask Recall",
            "Mask mAP50",
            "Mask mAP50-95"
        ],
        "Score (%)": [
            97.9, 96.1, 96.1, 80.1,
            91.4, 87.5, 86.8, 56.1
        ]
    })

    st.dataframe(
        metrics_df,
        use_container_width=True,
        hide_index=True
    )

    chart = px.bar(
        metrics_df,
        x="Metric",
        y="Score (%)",
        color="Score (%)",
        color_continuous_scale=["#0e7490", "#22d3ee"],
        text="Score (%)"
    )

    chart.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside"
    )

    chart.update_yaxes(range=[0, 110])

    chart = style_chart(chart)

    st.plotly_chart(
        chart,
        use_container_width=True
    )

    st.info(
        "FireGuard evaluation metrics have not yet been added here. "
        "We will only publish verified test metrics."
    )

    st.markdown("---")

    st.markdown("### Current Session Activity")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Fire Inspections", st.session_state.fire_inspections)
    c2.metric("Mobile Inspections", st.session_state.mobile_inspections)
    c3.metric("Fire Detections", st.session_state.total_fire_detections)
    c4.metric("Mobile Defects", st.session_state.total_mobile_defects)

    st.caption(
        "Session statistics reset when the application session restarts. "
        "They are not permanent production monitoring records."
    )


# =========================================================
# ABOUT SYSTEM
# =========================================================

elif page == "About System":

    render_html("""
    <div class="module-header">
        <div class="hero-label">ABOUT THE PLATFORM</div>
        <h1>SMARTFACTORY AI</h1>
        <p>
            Intelligent Industrial Safety and Visual Quality Inspection.
        </p>
    </div>
    """)

    st.markdown("### Project Overview")

    st.write("""
    SmartFactory AI is an integrated computer vision platform
    developed to support industrial safety monitoring and visual
    quality inspection.

    The platform combines two independently trained deep learning
    models into one unified application.
    """)

    st.markdown("### System Architecture")

    c1, c2 = st.columns(2)

    with c1:
        render_html("""
        <div class="info-card">
            <h3>🔥 FIREGUARD AI</h3>
            <p><b>Architecture:</b> YOLO26n Object Detection</p>
            <p><b>Classes:</b> Fire and Smoke</p>
            <p><b>Input:</b> Images and Videos</p>
            <p><b>Output:</b> Detection boxes and confidence scores</p>
        </div>
        """)

    with c2:
        render_html("""
        <div class="info-card">
            <h3>📱 MOBILEGUARD AI</h3>
            <p><b>Architecture:</b> YOLO26n Segmentation</p>
            <p><b>Classes:</b> Scratch, Oil and Stain</p>
            <p><b>Input:</b> Images</p>
            <p><b>Output:</b> Segmentation masks and confidence scores</p>
        </div>
        """)

    st.markdown("### Technology Stack")

    tech = pd.DataFrame({
        "Technology": [
            "Python",
            "YOLO26",
            "Ultralytics",
            "OpenCV",
            "Streamlit",
            "NumPy",
            "Pandas",
            "Plotly"
        ],
        "Purpose": [
            "Programming language",
            "Deep learning architecture",
            "Model training and inference",
            "Image and video processing",
            "Web application",
            "Numerical processing",
            "Data handling",
            "Interactive analytics"
        ]
    })

    st.dataframe(
        tech,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("### Important Limitations")

    st.warning("""
    SmartFactory AI is a research and decision-support prototype.

    FireGuard AI is not a certified fire alarm or replacement for
    industrial fire safety equipment.

    MobileGuard AI detects only its three trained defect categories.
    It is not a universal mobile quality certification system.

    AI predictions should be reviewed by qualified personnel.
    Performance may vary with lighting, camera quality and
    differences between uploaded images and training data.
    """)

    st.markdown("### Project Vision")

    st.write("""
    The vision of SmartFactory AI is to explore how computer vision
    and deep learning can support safer industrial environments,
    automated visual inspection and smarter manufacturing workflows.
    """)


# =========================================================
# FOOTER
# =========================================================

render_html("""
<div class="footer">
    <b style="color:#cbd5e1;">SMARTFACTORY AI</b><br><br>
    Intelligent Industrial Safety & Visual Quality Inspection<br>
    Powered by Computer Vision and Deep Learning<br><br>
    Research and Demonstration Platform | 2026
</div>
""")
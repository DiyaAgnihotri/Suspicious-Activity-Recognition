#!/usr/bin/env python
# coding: utf-8

# In[1]:


# ================================================================
# HYBRID ANOMALY DETECTION DASHBOARD  (frontend_app.py)
# ================================================================
import streamlit as st
import time
import cv2
from pathlib import Path

from integrated_code_anomaly import HybridAnomalyPipeline

# ------------------------------------------------
# PAGE CONFIG + STYLING
# ------------------------------------------------
st.set_page_config(
    page_title="Hybrid Anomaly Detection",
    layout="wide",
    page_icon="🎥",
)

CUSTOM_CSS = """
<style>
.block-container {
    padding-top: 1rem !important;
    padding-bottom: 1.5rem !important;
    padding-left: 2rem !important;
    padding-right: 2rem !important;
}

/* Cards */
.metric-card {
    padding: 0.8rem 1rem;
    border-radius: 0.9rem;
    background: rgba(17,24,39,0.85);
    border: 1px solid rgba(255,255,255,0.07);
    box-shadow: 0 6px 20px rgba(0,0,0,0.35);
}

.segment-chip {
    padding: 0.32rem 0.65rem;
    border-radius: 999px;
    background-color: #1e293b;
    display: inline-block;
    font-size: 0.75rem;
    margin-right: 0.35rem;
}

.subtle {
    color: #94a3b8;
    font-size: 0.9rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ------------------------------------------------
# FIX: Permanent save location
# ------------------------------------------------
FRONTEND_OUT_DIR = Path(r"D:\anamoly\frontend_output")
FRONTEND_OUT_DIR.mkdir(exist_ok=True)

# ------------------------------------------------
# HELPERS
# ------------------------------------------------
@st.cache_resource
def get_pipeline(stage1_dir: str, stage2_path: str, device: str = "cpu"):
    return HybridAnomalyPipeline(
        stage1_model_dir=stage1_dir,
        stage2_model_path=stage2_path,
        device=device,
    )

def record_from_webcam(duration_sec: int, output_path: str):
    """Record from default camera into an MP4 file."""
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open default camera.")

    # Basic safe defaults
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 20.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)

    # Use H.264 codec for better browser compatibility
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    start = time.time()
    while time.time() - start < duration_sec:
        ret, frame = cap.read()
        if not ret:
            break
        out.write(frame)

    cap.release()
    out.release()

def render_segments(segments):
    if not segments:
        st.info("No anomaly segments detected.")
        return

    for i, seg in enumerate(segments, 1):
        cls = seg["classification"]
        st.markdown(
            f"""
            <div class="metric-card">
                <div style="display:flex; justify-content:space-between;">
                    <div>
                        <div style="color:#9ca3af; font-size:0.85rem;">Segment {i}</div>
                        <div style="font-size:1.2rem; font-weight:600;">
                            {cls['class_name']} — {cls['severity_name']}
                        </div>
                    </div>
                    <div style="text-align:right; color:#9ca3af;">
                        <div>{seg['start_time']:.1f}s → {seg['end_time']:.1f}s</div>
                        <div>Duration: {(seg['end_time'] - seg['start_time']):.1f}s</div>
                    </div>
                </div>

                <div style="margin-top:0.7rem;">
                    <span class="segment-chip">Confidence: {cls['confidence']*100:.1f}%</span>
                    <span class="segment-chip">Class ID: {cls['class_id']}</span>
                    <span class="segment-chip">Frames: {seg['start_frame']} → {seg['end_frame']}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("<br>", unsafe_allow_html=True)

# ------------------------------------------------
# HEADER
# ------------------------------------------------
st.title("🎥 Hybrid Anomaly Detection Dashboard")
st.markdown(
    """
<div class="subtle">
Two-stage hybrid pipeline (ViT unsupervised + ImprovedClassifierSmall supervised with Grad-CAM).  
Upload a video or record from your camera, and view anomaly results instantly.
</div>
""",
    unsafe_allow_html=True,
)
st.markdown("---")

# ------------------------------------------------
# LAYOUT
# ------------------------------------------------
left_col, right_col = st.columns([0.95, 1.25])

# ============================================================
# LEFT – Controls
# ============================================================
with left_col:
    st.subheader("⚙️ Controls & Configuration")

    with st.expander("Model paths", expanded=True):
        stage1_dir = st.text_input(
            "Stage 1 directory",
            value=r"D:\anamoly\training_progress",
        )
        stage2_path = st.text_input(
            "Stage 2 model (.pth)",
            value=r"D:\anamoly\trained_models\stage2_enhanced\best_finetuned.pth",
        )
        device = st.selectbox("Device", ["cpu"], index=0)

    st.markdown("### 1. Input source")
    mode = st.radio("Choose input", ["Upload video", "Record from default camera"])

    uploaded_file = None
    webcam_duration = None
    if mode == "Upload video":
        uploaded_file = st.file_uploader(
            "Upload video", type=["mp4", "avi", "mov", "mkv"]
        )
    else:
        webcam_duration = st.slider("Recording duration (sec)", 5, 30, 10)

    st.markdown("### 2. Detection settings")
    col_t, col_s = st.columns(2)
    threshold_percentile = col_t.slider("Threshold percentile", 70, 95, 85)
    frame_skip = col_s.slider("Frame skip", 1, 10, 3)

    run_btn = st.button("🚀 Run Hybrid Detection", use_container_width=True)
    log_box = st.empty()

# ============================================================
# RIGHT – Output
# ============================================================
with right_col:
    st.subheader("📺 Output & Analytics")
    video_placeholder = st.empty()
    metrics_container = st.container()
    anomalies_summary_container = st.container()
    segments_container = st.container()
    json_expander = st.expander("📂 Raw JSON Output")


# ============================================================
# MAIN EXECUTION
# ============================================================
if run_btn:
    # create a folder for this run
    run_folder = FRONTEND_OUT_DIR / f"run_{int(time.time())}"
    run_folder.mkdir(exist_ok=True)

    input_path = run_folder / "input.mp4"
    output_path = run_folder / "output.mp4"

    # ---- load / record input
    if mode == "Upload video":
        if uploaded_file is None:
            left_col.error("Please upload a video first.")
            st.stop()
        with open(input_path, "wb") as f:
            f.write(uploaded_file.read())
    else:
        log_box.info("🎥 Recording from default camera…")
        record_from_webcam(webcam_duration, str(input_path))
        log_box.success(f"Recorded {webcam_duration} seconds from camera.")

    # ---- run pipeline
    log_box.info("📦 Loading hybrid pipeline…")
    pipeline = get_pipeline(stage1_dir, stage2_path, device=device)

    log_box.info("🚀 Running detection…")
    start = time.time()
    results = pipeline.process_video(
        video_path=str(input_path),
        output_path=str(output_path),
        threshold_percentile=threshold_percentile,
        frame_skip=frame_skip,
    )
    elapsed = time.time() - start

    if not results:
        left_col.error("Processing failed – check terminal logs for details.")
        st.stop()

    # ---- Re-encode video for browser compatibility (KEY FIX!)
    if output_path.exists():
        log_box.info("Converting video for browser playback...")
        browser_path = run_folder / "output_browser.mp4"
        
        # Read original video properties
        cap = cv2.VideoCapture(str(output_path))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        # Write with browser-compatible codec (H.264)
        fourcc = cv2.VideoWriter_fourcc(*"avc1")
        out = cv2.VideoWriter(str(browser_path), fourcc, fps, (width, height))
        
        # Copy all frames
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            out.write(frame)
        
        cap.release()
        out.release()
        
        # Display the browser-compatible version
        with open(browser_path, "rb") as f:
            video_bytes = f.read()

        video_placeholder.video(video_bytes)
        st.success("🎉 Output video ready!", icon="🚀")
        
    else:
        left_col.error("Output video file not found.")
        st.stop()

    # ---- metrics
    with metrics_container:
        st.markdown("#### 📊 Run overview")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total frames", results.get("total_frames", 0))
        c2.metric("Stage 1 processed", results.get("processed_frames", 0))
        c3.metric("Anomaly segments", len(results.get("anomaly_segments", [])))
        st.caption(
            f"Time: {elapsed/60:.2f} min • "
            f"Threshold: {results.get('threshold', 0):.3f} • "
            f"Suspicious frames: {results.get('suspicious_frames', 0)}"
        )

    # ---- high-level anomaly type summary (clear text, not in video)
    with anomalies_summary_container:
        segs = results.get("anomaly_segments", [])
        if segs:
            st.markdown("#### 🧠 Top anomaly types in this run")
            # count per class
            counts = {}
            for seg in segs:
                name = seg["classification"]["class_name"]
                counts[name] = counts.get(name, 0) + 1
            for cls_name, cnt in counts.items():
                st.markdown(f"- **{cls_name}**: {cnt} segment(s)")
        else:
            st.markdown("#### 🧠 Top anomaly types in this run")
            st.write("No anomalies were detected.")

    # ---- detailed segments
    with segments_container:
        st.markdown("#### 🚨 Detected anomaly segments")
        render_segments(results.get("anomaly_segments", []))

    # ---- raw JSON
    with json_expander:
        st.json(results)


# In[ ]:





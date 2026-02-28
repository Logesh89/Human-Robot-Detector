"""
Human vs Robot Detector – Streamlit Application
Ultra-premium dark UI with real-time detection.
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import time
import io
import base64
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import tempfile
import os
from pathlib import Path

# ── Page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="VisionX | Human · Robot Detector",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800;900&family=Space+Grotesk:wght@400;500;600;700&display=swap');

/* ── Root variables ── */
:root {
    --bg-primary:   #0A0E1A;
    --bg-secondary: #111827;
    --bg-card:      #161D2E;
    --accent-cyan:  #00D4FF;
    --accent-green: #00E676;
    --accent-purple:#7C3AED;
    --accent-pink:  #EC4899;
    --text-primary: #E2E8F0;
    --text-muted:   #64748B;
    --border:       rgba(0,212,255,0.15);
    --glow-cyan:    0 0 24px rgba(0,212,255,0.4);
    --glow-green:   0 0 24px rgba(0,230,118,0.4);
}

/* ── Global ── */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif !important;
    background-color: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}
.main { background: var(--bg-primary) !important; }
.block-container { padding: 1.5rem 2rem !important; max-width: 1400px !important; }

/* ── Sidebar ── */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0D1321 0%, #111827 100%) !important;
    border-right: 1px solid var(--border) !important;
}
section[data-testid="stSidebar"] * { color: var(--text-primary) !important; }

/* ── Hero header ── */
.hero-container {
    background: linear-gradient(135deg, #0D1321 0%, #1A0533 50%, #0D1321 100%);
    border: 1px solid var(--border);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
    text-align: center;
}
.hero-container::before {
    content: '';
    position: absolute; top:-50%; left:-50%;
    width: 200%; height: 200%;
    background: radial-gradient(ellipse at center, rgba(0,212,255,0.06) 0%, transparent 60%);
    animation: pulse-bg 4s ease-in-out infinite;
}
@keyframes pulse-bg {
    0%,100% { opacity:0.5; transform:scale(1); }
    50%      { opacity:1;   transform:scale(1.05); }
}
.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 3rem; font-weight: 700;
    background: linear-gradient(135deg, #00D4FF, #7C3AED, #00E676);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
}
.hero-subtitle {
    font-size: 1.1rem; color: var(--text-muted); font-weight: 400;
}
.status-dot {
    display: inline-block; width: 10px; height: 10px;
    background: var(--accent-green); border-radius: 50%;
    box-shadow: 0 0 10px var(--accent-green);
    animation: blink 1.5s ease-in-out infinite;
    margin-right: 6px; vertical-align: middle;
}
@keyframes blink { 0%,100%{opacity:1} 50%{opacity:0.3} }

/* ── Stat cards ── */
.stat-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    position: relative;
    overflow: hidden;
    transition: transform 0.3s ease, box-shadow 0.3s ease;
}
.stat-card:hover { transform: translateY(-4px); box-shadow: var(--glow-cyan); }
.stat-card::after {
    content: '';
    position: absolute; bottom: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, var(--accent-cyan), var(--accent-purple));
}
.stat-number {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.8rem; font-weight: 700;
    background: linear-gradient(135deg, #00D4FF, #7C3AED);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.stat-label { font-size: 0.85rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.08em; }

/* ── Detection badge ── */
.badge-human {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    background: rgba(0,230,118,0.15); border: 1px solid rgba(0,230,118,0.4);
    color: #00E676; font-weight: 600; font-size: 0.85rem;
}
.badge-robot {
    display: inline-block; padding: 4px 14px; border-radius: 20px;
    background: rgba(0,180,255,0.15); border: 1px solid rgba(0,180,255,0.4);
    color: #00B4FF; font-weight: 600; font-size: 0.85rem;
}

/* ── Upload zone ── */
.upload-zone {
    background: var(--bg-card);
    border: 2px dashed rgba(0,212,255,0.3);
    border-radius: 16px; padding: 2rem; text-align: center;
    transition: border-color 0.3s;
}
.upload-zone:hover { border-color: var(--accent-cyan); }

/* ── Buttons ── */
.stButton>button {
    background: linear-gradient(135deg, #00D4FF, #7C3AED) !important;
    color: #000 !important; font-weight: 700 !important;
    border: none !important; border-radius: 10px !important;
    padding: 0.6rem 2rem !important;
    transition: all 0.3s ease !important;
    letter-spacing: 0.04em !important;
}
.stButton>button:hover {
    transform: translateY(-2px) !important;
    box-shadow: var(--glow-cyan) !important;
    filter: brightness(1.1) !important;
}

/* ── Sliders & selects ── */
div[data-baseweb="slider"] div[role="slider"] { background: var(--accent-cyan) !important; }
div[data-baseweb="select"] > div { background: var(--bg-card) !important; border-color: var(--border) !important; }

/* ── Result containers ── */
.result-card {
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 16px; padding: 1.2rem;
    margin-top: 1rem;
}
.result-label { font-size: 0.75rem; color: var(--text-muted); text-transform: uppercase; letter-spacing: 0.1em; margin-bottom: 0.2rem; }
.section-header {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem; font-weight: 600;
    color: var(--accent-cyan); margin-bottom: 1rem;
    border-bottom: 1px solid var(--border); padding-bottom: 0.5rem;
}

/* ── Progress bars ── */
.stProgress > div > div > div { background: linear-gradient(90deg, #00D4FF, #7C3AED) !important; }

/* ── Tabs ── */
button[data-baseweb="tab"] { color: var(--text-muted) !important; font-weight: 500 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color: var(--accent-cyan) !important; font-weight: 700 !important; }
div[data-baseweb="tab-highlight"] { background: var(--accent-cyan) !important; }
div[data-baseweb="tab-border"] { background: var(--border) !important; }

/* ── Info boxes ── */
div[data-testid="stInfo"] { background: rgba(0,212,255,0.1) !important; border-color: var(--accent-cyan) !important; }
div[data-testid="stSuccess"] { background: rgba(0,230,118,0.1) !important; border-color: var(--accent-green) !important; }
div[data-testid="stWarning"] { background: rgba(250,173,20,0.1) !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 6px; }
::-webkit-scrollbar-track { background: var(--bg-secondary); }
::-webkit-scrollbar-thumb { background: var(--accent-cyan); border-radius: 3px; }

/* ── File uploader ── */
section[data-testid="stFileUploadDropzone"] {
    background: var(--bg-card) !important;
    border: 2px dashed rgba(0,212,255,0.3) !important;
    border-radius: 12px !important;
    transition: border-color 0.3s !important;
}
section[data-testid="stFileUploadDropzone"]:hover { border-color: var(--accent-cyan) !important; }
</style>
""", unsafe_allow_html=True)


# ── Cached detector ───────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_detector(model_size: str, conf: float):
    from detector import HumanRobotDetector
    return HumanRobotDetector(model_size=model_size, conf_threshold=conf)


# ── Helper: PIL → b64 for download ───────────────────────────────────────────
def pil_to_b64(img: Image.Image, fmt="PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()


# ── Plotly gauge chart ────────────────────────────────────────────────────────
def make_gauge(value: float, label: str, color: str) -> go.Figure:
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        number={"suffix": "%", "font": {"size": 28, "color": "#E2E8F0"}},
        title={"text": label, "font": {"size": 13, "color": "#64748B"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#334155", "tickfont": {"color": "#64748B"}},
            "bar": {"color": color, "thickness": 0.25},
            "bgcolor": "#161D2E",
            "borderwidth": 0,
            "steps": [
                {"range": [0,  40], "color": "#1E293B"},
                {"range": [40, 70], "color": "#1E3A4C"},
                {"range": [70, 100],"color": "#1E4038"},
            ],
            "threshold": {
                "line": {"color": color, "width": 3},
                "thickness": 0.75, "value": value * 100,
            },
        },
    ))
    fig.update_layout(
        paper_bgcolor="#161D2E", plot_bgcolor="#161D2E",
        height=200, margin=dict(t=30, b=10, l=20, r=20),
        font_color="#E2E8F0",
    )
    return fig


# ── Plotly bar chart for breakdown ───────────────────────────────────────────
def make_bar(humans: int, robots: int) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=["Humans", "Robots"],
        y=[humans, robots],
        marker_color=["#00E676", "#00D4FF"],
        marker_line_color=["#00B050", "#0099BB"],
        marker_line_width=1.5,
        width=0.4,
        text=[humans, robots],
        textposition="outside",
        textfont={"color": "#E2E8F0", "size": 18, "family": "Space Grotesk"},
    ))
    fig.update_layout(
        paper_bgcolor="#161D2E", plot_bgcolor="#161D2E",
        height=220, margin=dict(t=20, b=10, l=10, r=10),
        showlegend=False,
        xaxis=dict(tickfont={"color": "#94A3B8", "size": 13}, gridcolor="#1E293B"),
        yaxis=dict(tickfont={"color": "#94A3B8"}, gridcolor="#1E293B", zeroline=False),
    )
    return fig


# ── Confidence radial chart ───────────────────────────────────────────────────
def make_donut(conf: float, label: str) -> go.Figure:
    color = "#00E676" if label == "Human" else "#00D4FF"
    fig = go.Figure(go.Pie(
        values=[conf * 100, 100 - conf * 100],
        hole=0.72,
        marker=dict(colors=[color, "#1E293B"]),
        textinfo="none",
        showlegend=False,
    ))
    fig.update_layout(
        paper_bgcolor="#161D2E", plot_bgcolor="#161D2E",
        height=160, margin=dict(t=10, b=10, l=10, r=10),
        annotations=[dict(
            text=f"<b>{conf:.0%}</b>",
            font=dict(size=22, color="#E2E8F0", family="Space Grotesk"),
            showarrow=False,
        )],
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 1rem 0 1.5rem;">
        <div style="font-size:3rem;">🤖</div>
        <div style="font-family:'Space Grotesk',sans-serif; font-size:1.3rem; font-weight:700;
                    background:linear-gradient(135deg,#00D4FF,#7C3AED);
                    -webkit-background-clip:text; -webkit-text-fill-color:transparent;">
            VisionX
        </div>
        <div style="font-size:0.75rem; color:#64748B; margin-top:2px;">Human · Robot Detector</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### ⚙️ Model Settings")
    model_size = st.selectbox(
        "YOLOv8 Model Size",
        options=["n", "s", "m", "l"],
        index=0,
        format_func=lambda x: {"n": "Nano (Fastest)", "s": "Small", "m": "Medium", "l": "Large (Best)"}.get(x, x),
        help="Larger models are more accurate but slower to run."
    )

    conf_threshold = st.slider(
        "Confidence Threshold", min_value=0.10, max_value=0.90,
        value=0.35, step=0.05,
        help="Minimum confidence to show a detection."
    )

    st.markdown("---")
    st.markdown("### 🎨 Overlay Settings")
    show_info_panel = st.toggle("Show Sub-score Panel", value=True)
    show_legend      = st.toggle("Show Legend", value=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.75rem; color:#64748B; text-align:center; line-height:1.8;">
        <b style='color:#94A3B8'>Model:</b> YOLOv8 + Heuristics<br>
        <b style='color:#94A3B8'>Fallback:</b> OpenCV HOG<br>
        <b style='color:#94A3B8'>Framework:</b> Streamlit<br>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  MAIN CONTENT
# ══════════════════════════════════════════════════════════════════════════════

# ── Hero ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-container">
    <div class="hero-title">🤖 VisionX Detector</div>
    <div class="hero-subtitle">
        <span class="status-dot"></span>
        AI-Powered Computer Vision · Real-Time Human vs Robot Classification
    </div>
    <div style="margin-top:1rem; display:flex; justify-content:center; gap:1.5rem; flex-wrap:wrap;">
        <span style="background:rgba(0,212,255,0.12); border:1px solid rgba(0,212,255,0.3);
                     padding:4px 16px; border-radius:20px; font-size:0.82rem; color:#00D4FF;">
            YOLOv8 Object Detection
        </span>
        <span style="background:rgba(124,58,237,0.12); border:1px solid rgba(124,58,237,0.3);
                     padding:4px 16px; border-radius:20px; font-size:0.82rem; color:#A78BFA;">
            Heuristic Classification
        </span>
        <span style="background:rgba(0,230,118,0.12); border:1px solid rgba(0,230,118,0.3);
                     padding:4px 16px; border-radius:20px; font-size:0.82rem; color:#00E676;">
            Real-Time Video
        </span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Load detector ─────────────────────────────────────────────────────────────
with st.spinner("⚡ Loading AI model…"):
    detector = load_detector(model_size, conf_threshold)
st.success("✅ Model ready!", icon="⚡")

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_img, tab_vid, tab_webcam, tab_about = st.tabs([
    "🖼️  Image Detection",
    "🎬  Video Detection",
    "📷  Webcam (Live)",
    "ℹ️  About & Guide",
])


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 1 – Image Detection
# ══════════════════════════════════════════════════════════════════════════════
with tab_img:
    st.markdown('<div class="section-header">📸 Upload an Image</div>', unsafe_allow_html=True)

    uploaded = st.file_uploader(
        "Drop an image here (JPG, PNG, WEBP, BMP)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="img_upload",
    )

    if uploaded:
        img_pil = Image.open(uploaded).convert("RGB")

        col_raw, col_res = st.columns(2, gap="medium")

        with col_raw:
            st.markdown('<div class="result-label">Original Image</div>', unsafe_allow_html=True)
            st.image(img_pil, use_column_width=True)

        with st.spinner("🔍 Analysing image…"):
            t0 = time.time()
            result_img, detections = detector.detect_pil(img_pil)
            elapsed = time.time() - t0

        with col_res:
            st.markdown('<div class="result-label">Detection Result</div>', unsafe_allow_html=True)
            st.image(result_img, use_column_width=True)

        stats = detector.summary_stats(detections)

        # ── Stat cards ───────────────────────────────────────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        for col, num, lbl in [
            (c1, stats["total"],   "Total Detected"),
            (c2, stats["humans"],  "Humans"),
            (c3, stats["robots"],  "Robots"),
            (c4, f"{elapsed:.2f}s", "Inference Time"),
        ]:
            with col:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-number">{num}</div>
                    <div class="stat-label">{lbl}</div>
                </div>""", unsafe_allow_html=True)

        # ── Charts ───────────────────────────────────────────────────────────
        if detections:
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown('<div class="section-header">📊 Analysis Dashboard</div>', unsafe_allow_html=True)

            chart_col, list_col = st.columns([1.2, 1], gap="large")

            with chart_col:
                st.plotly_chart(
                    make_bar(stats["humans"], stats["robots"]),
                    use_container_width=True, config={"displayModeBar": False}
                )

            with list_col:
                st.markdown("**Detection Details**")
                for i, det in enumerate(detections, 1):
                    badge = "badge-human" if det.label == "Human" else "badge-robot"
                    st.markdown(f"""
                    <div style="display:flex; align-items:center; gap:10px; padding:8px 0;
                                border-bottom:1px solid rgba(255,255,255,0.06);">
                        <span style="color:#64748B; font-size:0.8rem;">#{i:02d}</span>
                        <span class="{badge}">{det.label}</span>
                        <span style="font-size:0.82rem; color:#94A3B8;">{det.confidence:.1%} confidence</span>
                    </div>""", unsafe_allow_html=True)

            # Sub-scores
            if show_info_panel and any(d.extra_info for d in detections):
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown('<div class="section-header">🔬 Heuristic Sub-scores</div>', unsafe_allow_html=True)
                rows = []
                for i, det in enumerate(detections, 1):
                    if det.extra_info:
                        rows.append({
                            "#": i,
                            "Label": det.label,
                            "Confidence": f"{det.confidence:.1%}",
                            "Skin Score": det.extra_info.get("skin_score", "-"),
                            "Metal Score": det.extra_info.get("metal_score", "-"),
                            "Edge Density": det.extra_info.get("edge_density", "-"),
                            "Aspect Score": det.extra_info.get("aspect_score", "-"),
                        })
                if rows:
                    df = pd.DataFrame(rows)
                    st.dataframe(df, use_container_width=True, hide_index=True)

            # Download
            st.markdown("<br>", unsafe_allow_html=True)
            buf = io.BytesIO()
            result_img.save(buf, format="PNG")
            st.download_button(
                label="⬇️  Download Result Image",
                data=buf.getvalue(),
                file_name="visionx_result.png",
                mime="image/png",
            )
        else:
            st.info("No humans or robots detected. Try a different image or lower the confidence threshold.")

    else:
        st.markdown("""
        <div class="upload-zone">
            <div style="font-size:3rem; margin-bottom:0.5rem;">🖼️</div>
            <div style="font-size:1rem; color:#94A3B8;">Upload an image to start detection</div>
            <div style="font-size:0.8rem; color:#64748B; margin-top:0.3rem;">Supports JPG, PNG, WEBP, BMP · Max 200 MB</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 2 – Video Detection
# ══════════════════════════════════════════════════════════════════════════════
with tab_vid:
    st.markdown('<div class="section-header">🎬 Upload a Video</div>', unsafe_allow_html=True)

    vid_file = st.file_uploader(
        "Drop a video here (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        key="vid_upload",
    )

    col_opt1, col_opt2, _ = st.columns([1, 1, 2])
    with col_opt1:
        skip_frames = st.number_input("Process every N frames", min_value=1, max_value=10, value=2)
    with col_opt2:
        max_frames = st.number_input("Max frames to process", min_value=10, max_value=500, value=120)

    if vid_file:
        # Save to temp
        tfile = tempfile.NamedTemporaryFile(delete=False, suffix=Path(vid_file.name).suffix)
        tfile.write(vid_file.read())
        tfile.flush()

        st.markdown("**Preview of uploaded video:**")
        st.video(tfile.name)

        if st.button("🚀 Run Detection on Video", use_container_width=True):
            cap = cv2.VideoCapture(tfile.name)
            fps_in  = cap.get(cv2.CAP_PROP_FPS) or 25
            total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            # Output video writer
            out_path = tfile.name.replace(Path(tfile.name).suffix, "_result.mp4")
            fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
            w_out    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h_out    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            writer   = cv2.VideoWriter(out_path, fourcc, fps_in, (w_out, h_out))

            prog_bar   = st.progress(0, text="Processing video…")
            frame_placeholder = st.empty()
            stats_placeholder  = st.empty()

            frame_idx   = 0
            processed   = 0
            all_stats: list[dict] = []
            last_frame  = None

            while cap.isOpened() and processed < max_frames:
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % skip_frames == 0:
                    ann, dets = detector.detect_video_frame(frame)
                    writer.write(ann)
                    s = detector.summary_stats(dets)
                    s["frame"] = frame_idx
                    all_stats.append(s)

                    # Show preview every 5 processed frames
                    if processed % 5 == 0:
                        rgb = cv2.cvtColor(ann, cv2.COLOR_BGR2RGB)
                        frame_placeholder.image(rgb, caption=f"Frame {frame_idx}", use_column_width=True)
                        stats_placeholder.markdown(f"""
                        <div style="display:flex; gap:1rem; flex-wrap:wrap; margin:0.5rem 0;">
                            <span style="color:#00E676;">👤 Humans: <b>{s['humans']}</b></span>
                            <span style="color:#00D4FF;">🤖 Robots: <b>{s['robots']}</b></span>
                            <span style="color:#94A3B8;">🎯 Avg conf: <b>{s['avg_confidence']:.0%}</b></span>
                        </div>""", unsafe_allow_html=True)

                    processed += 1
                    prog_bar.progress(min(processed / max_frames, 1.0), text=f"Frame {frame_idx} / {total_f}")

                else:
                    writer.write(frame)

                frame_idx += 1

            cap.release()
            writer.release()
            prog_bar.progress(1.0, text="✅ Done!")

            # Summary chart
            if all_stats:
                df_vid = pd.DataFrame(all_stats)
                fig_vid = go.Figure()
                fig_vid.add_trace(go.Scatter(
                    x=df_vid["frame"], y=df_vid["humans"],
                    name="Humans", line=dict(color="#00E676", width=2), fill="tozeroy",
                    fillcolor="rgba(0,230,118,0.1)",
                ))
                fig_vid.add_trace(go.Scatter(
                    x=df_vid["frame"], y=df_vid["robots"],
                    name="Robots", line=dict(color="#00D4FF", width=2), fill="tozeroy",
                    fillcolor="rgba(0,212,255,0.1)",
                ))
                fig_vid.update_layout(
                    title="Detections per Frame",
                    paper_bgcolor="#161D2E", plot_bgcolor="#161D2E",
                    height=300, font_color="#E2E8F0",
                    legend=dict(bgcolor="#1E293B"),
                    xaxis=dict(title="Frame", gridcolor="#1E293B"),
                    yaxis=dict(title="Count", gridcolor="#1E293B"),
                )
                st.plotly_chart(fig_vid, use_container_width=True, config={"displayModeBar": False})

            # Download result video
            with open(out_path, "rb") as f:
                st.download_button(
                    "⬇️  Download Annotated Video",
                    data=f.read(),
                    file_name="visionx_video_result.mp4",
                    mime="video/mp4",
                )

            os.unlink(tfile.name)
    else:
        st.markdown("""
        <div class="upload-zone">
            <div style="font-size:3rem; margin-bottom:0.5rem;">🎬</div>
            <div style="font-size:1rem; color:#94A3B8;">Upload a video to run frame-by-frame detection</div>
            <div style="font-size:0.8rem; color:#64748B; margin-top:0.3rem;">Supports MP4, AVI, MOV, MKV · Max 200 MB</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 3 – Webcam (Live)
# ══════════════════════════════════════════════════════════════════════════════
with tab_webcam:
    st.markdown('<div class="section-header">📷 Live Webcam Detection</div>', unsafe_allow_html=True)
    st.info("💡 **Note**: Webcam access requires running locally. Each click captures a snapshot from your webcam and runs detection.", icon="📷")

    col_btn1, col_btn2, col_btn3 = st.columns([1, 1, 2])
    with col_btn1:
        capture_btn = st.button("📷 Capture & Detect", use_container_width=True)
    with col_btn2:
        cam_id = st.number_input("Camera Index", min_value=0, max_value=4, value=0)

    if capture_btn:
        cap = cv2.VideoCapture(int(cam_id))
        if not cap.isOpened():
            st.error("❌ Could not open camera. Ensure a webcam is connected and accessible.")
        else:
            ret, frame = cap.read()
            cap.release()
            if ret:
                with st.spinner("🔍 Running detection…"):
                    ann, dets = detector.detect_video_frame(frame)

                c_orig, c_det = st.columns(2)
                with c_orig:
                    st.markdown('<div class="result-label">Captured Frame</div>', unsafe_allow_html=True)
                    st.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), use_column_width=True)
                with c_det:
                    st.markdown('<div class="result-label">Detection Result</div>', unsafe_allow_html=True)
                    st.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), use_column_width=True)

                stats = detector.summary_stats(dets)
                st.markdown(f"""
                <div style="display:flex; gap:2rem; flex-wrap:wrap; justify-content:center; padding:1rem;">
                    <div class="stat-card" style="min-width:140px;">
                        <div class="stat-number">{stats['humans']}</div>
                        <div class="stat-label">Humans</div>
                    </div>
                    <div class="stat-card" style="min-width:140px;">
                        <div class="stat-number">{stats['robots']}</div>
                        <div class="stat-label">Robots</div>
                    </div>
                    <div class="stat-card" style="min-width:140px;">
                        <div class="stat-number">{stats['avg_confidence']:.0%}</div>
                        <div class="stat-label">Avg Confidence</div>
                    </div>
                </div>""", unsafe_allow_html=True)

                if dets:
                    for i, det in enumerate(dets, 1):
                        badge = "badge-human" if det.label == "Human" else "badge-robot"
                        g1, g2 = st.columns([1, 2])
                        with g1:
                            st.markdown(f'<span class="{badge}">#{i} {det.label}</span>', unsafe_allow_html=True)
                        with g2:
                            st.progress(det.confidence, text=f"{det.confidence:.1%}")
            else:
                st.error("❌ Failed to capture a frame from the camera.")

    st.markdown("---")
    st.markdown("""
    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:12px; padding:1.2rem;">
        <div style="font-weight:600; margin-bottom:0.5rem; color:#94A3B8;">📡 Continuous Mode (External Tool)</div>
        <div style="font-size:0.85rem; color:#64748B; line-height:1.6;">
            For true real-time detection, Streamlit's architecture limits live streaming.
            Use the button above to capture individual frames. For continuous video,
            run the detection script directly: <code style="color:#00D4FF;">python run_webcam.py</code>
        </div>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  TAB 4 – About
# ══════════════════════════════════════════════════════════════════════════════
with tab_about:
    st.markdown('<div class="section-header">ℹ️ About VisionX</div>', unsafe_allow_html=True)

    st.markdown("""
    <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:2rem; margin-bottom:1.5rem;">
        <h3 style="color:#00D4FF; margin-top:0;">🧠 How Detection Works</h3>
        <div style="color:#94A3B8; line-height:1.9;">
            <b style="color:#E2E8F0;">Stage 1 – Object Detection:</b>
            YOLOv8 (nano to large) scans the image and identifies bounding boxes
            for persons and potential robot classes (robots, androids, mannequins, statues…)<br><br>
            <b style="color:#E2E8F0;">Stage 2 – Heuristic Classification:</b>
            For detected persons, a multi-feature heuristic re-scores each bbox:
        </div>
        <ul style="color:#94A3B8; line-height:2; margin-top:0.5rem;">
            <li><b style="color:#00E676;">Skin-tone analysis</b> — Humans show warm hue clusters in HSV space</li>
            <li><b style="color:#00D4FF;">Metallic surface detection</b> — Robots exhibit low-saturation, high-value pixels</li>
            <li><b style="color:#A78BFA;">Edge density</b> — Mechanical structures produce sharp, regular edges</li>
            <li><b style="color:#EC4899;">Aspect ratio</b> — Humans are typically tall & narrow vs robots</li>
        </ul>
        <b style="color:#E2E8F0;">Fallback:</b>
        <span style="color:#94A3B8;"> If YOLO is unavailable, OpenCV HOG pedestrian detector is used.</span>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:1.5rem;">
            <h4 style="color:#00E676; margin-top:0;">✅ Quick Start Guide</h4>
            <ol style="color:#94A3B8; line-height:2.2; margin:0; padding-left:1.2rem;">
                <li>Select model size in the sidebar (Nano = fastest)</li>
                <li>Adjust confidence threshold</li>
                <li>Click <b style="color:#00D4FF;">Image Detection</b> tab</li>
                <li>Upload any image (JPG/PNG/WEBP)</li>
                <li>View annotated bounding boxes + analytics dashboard</li>
                <li>Download result with one click</li>
            </ol>
        </div>""", unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div style="background:var(--bg-card); border:1px solid var(--border); border-radius:16px; padding:1.5rem;">
            <h4 style="color:#A78BFA; margin-top:0;">🎯 Tips for Best Results</h4>
            <ul style="color:#94A3B8; line-height:2.2; margin:0; padding-left:1.2rem;">
                <li>Use <b>YOLOv8m or YOLOv8l</b> for higher accuracy</li>
                <li>Lower confidence threshold for partial/occluded subjects</li>
                <li>Good lighting improves skin-tone detection</li>
                <li>Videos: skip-2 gives a good speed/quality balance</li>
                <li>Webcam: ensure proper permissions in your browser</li>
            </ul>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Tech stack table
    st.markdown('<div class="section-header">🛠️ Tech Stack</div>', unsafe_allow_html=True)
    tech_data = {
        "Component": ["Object Detection", "Classification", "Fallback Detector", "Web UI", "Charts", "Image Processing"],
        "Technology": ["YOLOv8 (Ultralytics)", "Custom HSV/Edge Heuristics", "OpenCV HOG", "Streamlit", "Plotly", "OpenCV + Pillow"],
        "Version": ["≥ 8.1.0", "N/A", "Built-in", "≥ 1.32.0", "≥ 5.18.0", "≥ 4.9.0 / 10.2.0"],
    }
    st.dataframe(pd.DataFrame(tech_data), use_container_width=True, hide_index=True)

    # Legend
    if show_legend:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown('<div class="section-header">🎨 Legend</div>', unsafe_allow_html=True)
        lc1, lc2 = st.columns(2)
        with lc1:
            st.markdown("""
            <div style="display:flex; align-items:center; gap:12px; padding:12px 16px;
                        background:rgba(0,230,118,0.08); border:1px solid rgba(0,230,118,0.3);
                        border-radius:10px;">
                <div style="width:20px; height:20px; border-radius:4px; background:#00E676;"></div>
                <div><b style="color:#00E676;">Human</b><br>
                <span style="font-size:0.8rem; color:#64748B;">Green bounding box · High skin-tone score</span></div>
            </div>""", unsafe_allow_html=True)
        with lc2:
            st.markdown("""
            <div style="display:flex; align-items:center; gap:12px; padding:12px 16px;
                        background:rgba(0,212,255,0.08); border:1px solid rgba(0,212,255,0.3);
                        border-radius:10px;">
                <div style="width:20px; height:20px; border-radius:4px; background:#00D4FF;"></div>
                <div><b style="color:#00D4FF;">Robot</b><br>
                <span style="font-size:0.8rem; color:#64748B;">Cyan bounding box · High metal/edge score</span></div>
            </div>""", unsafe_allow_html=True)


# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align:center; padding:1.5rem; border-top:1px solid rgba(0,212,255,0.1);
            color:#334155; font-size:0.8rem;">
    VisionX Detector · Built with
    <span style="color:#EC4899;">♥</span> using
    <span style="color:#00D4FF;">Streamlit</span> +
    <span style="color:#7C3AED;">YOLOv8</span> +
    <span style="color:#00E676;">OpenCV</span>
</div>
""", unsafe_allow_html=True)

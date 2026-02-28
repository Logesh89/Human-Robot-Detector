import io

import numpy as np
import streamlit as st
from PIL import Image

from ultralytics import YOLO


st.set_page_config(page_title="Human-Robot Detector", layout="wide")

st.title("Human-Robot Detector")
st.write("Upload an image and run object detection (uses Ultralytics YOLO).")

with st.sidebar:
    st.header("Settings")
    model_choice = st.selectbox("Model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
    conf = st.slider("Confidence threshold", 0.1, 1.0, 0.25, 0.05)
    load_model = st.button("Load model")

if 'model' not in st.session_state:
    st.session_state.model = None

if load_model or st.session_state.model is None:
    try:
        with st.spinner(f"Loading {model_choice}..."):
            st.session_state.model = YOLO(model_choice)
        st.success("Model loaded")
    except Exception as e:
        st.session_state.model = None
        st.error(f"Failed to load model: {e}")

uploaded = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])

if uploaded:
    try:
        image = Image.open(uploaded).convert("RGB")
        st.image(image, caption="Input", use_column_width=True)

        if st.button("Run detection"):
            if st.session_state.model is None:
                st.error("Model is not loaded. Click 'Load model' in the sidebar.")
            else:
                with st.spinner("Running inference..."):
                    results = st.session_state.model.predict(source=np.array(image), conf=conf, imgsz=640)
                    res = results[0]
                    annotated = res.plot()
                    annotated_img = Image.fromarray(annotated)
                    st.image(annotated_img, caption="Detected", use_column_width=True)

                    buf = io.BytesIO()
                    annotated_img.save(buf, format="PNG")
                    buf.seek(0)
                    st.download_button("Download annotated image", data=buf, file_name="annotated.png", mime="image/png")
    except Exception as e:
        st.error(f"Error processing image: {e}")

with st.expander("About"):
    st.write(
        "This demo uses Ultralytics YOLO to run object detection on uploaded images. "
        "Model weights (e.g., `yolov8n.pt`) will be downloaded automatically when first loaded."
    )

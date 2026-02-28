# Human-Robot Detector — Streamlit App

A simple Streamlit front-end for running Ultralytics YOLO object detection on uploaded images.

Quick start (local):

1. Create a virtual environment (recommended).
2. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

3. Run the app:

```bash
streamlit run streamlit_app.py
```

Notes:
- The first time you load a YOLO model (e.g., `yolov8n.pt`) the weights will be downloaded automatically.
- This repository already contains a `requirements.txt` listing `streamlit`, `ultralytics`, and other required libraries.

Deploying to Streamlit Community Cloud:

1. Push this repository to GitHub.
2. Create a new app on Streamlit Cloud and link the repo.
3. Set the main file to `streamlit_app.py` and deploy.
# 🤖 VisionX — Human vs Robot Detector

> AI-powered Computer Vision web app built with **Streamlit + YOLOv8 + OpenCV**

---

## ✨ Features

| Feature | Description |
|---|---|
| 🖼️ Image Detection | Upload JPG/PNG/WEBP/BMP, get annotated bounding boxes |
| 🎬 Video Detection | Frame-by-frame analysis with real-time preview & timeline chart |
| 📷 Webcam Snapshots | Capture & classify from your live webcam |
| 📊 Analytics Dashboard | Bar charts, sub-score tables, confidence metrics |
| ⬇️ Download Results | Save annotated images & videos |

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the app
streamlit run app.py
```

Open your browser at **http://localhost:8501**

---

## 🧠 How It Works

```
Input Image/Video
       │
       ▼
  YOLOv8 Detection (persons + robot-class objects)
       │
       ▼
  Heuristic Classifier
  ├── Skin-tone HSV analysis  → High score = Human
  ├── Metallic surface score  → High score = Robot
  ├── Edge density (Canny)    → High score = Robot
  └── Aspect ratio heuristic  → Unusual = Robot
       │
       ▼
  Annotated output + Stats
```

**Fallback**: If `ultralytics` is unavailable, the OpenCV HOG pedestrian detector is used automatically.

---

## 📁 Project Structure

```
human-robot-detector/
├── app.py              # Main Streamlit application
├── detector.py         # Detection engine (YOLOv8 + heuristics)
├── run_webcam.py       # Standalone continuous webcam script
├── requirements.txt    # Python dependencies
└── .streamlit/
    └── config.toml     # Theme & server config
```

---

## ⚙️ Model Options

| Size | Speed | Accuracy | Use Case |
|---|---|---|---|
| `n` (Nano) | ⚡ Fastest | ★★☆☆ | Real-time / low-end hardware |
| `s` (Small) | 🚀 Fast | ★★★☆ | General use |
| `m` (Medium) | ⚖️ Balanced | ★★★★ | Best default |
| `l` (Large) | 🐢 Slower | ★★★★★ | Maximum accuracy |

---

## 📡 Continuous Webcam Mode

For real-time continuous detection (outside Streamlit):

```bash
python run_webcam.py
```

Press **`q`** to quit.

---

## 🎨 Color Legend

- 🟢 **Green** bounding box → **Human** detected
- 🔵 **Cyan** bounding box → **Robot** detected

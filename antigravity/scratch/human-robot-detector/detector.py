"""
Human vs Robot Detection Engine
Uses YOLOv8 for object detection + custom heuristics for robot classification.
"""

import cv2
import numpy as np
from PIL import Image
import time
from dataclasses import dataclass, field
from typing import Optional
import warnings
warnings.filterwarnings("ignore")


@dataclass
class Detection:
    label: str           # "Human" or "Robot"
    confidence: float    # 0.0 - 1.0
    bbox: tuple          # (x1, y1, x2, y2)
    color: tuple = field(default_factory=lambda: (0, 0, 255))
    extra_info: dict = field(default_factory=dict)


# Color palette
HUMAN_COLOR  = (0, 230, 118)    # neon green (BGR)
ROBOT_COLOR  = (0, 180, 255)    # neon cyan  (BGR)
UNKNOWN_COLOR= (200, 200, 200)  # grey


def _color_variance(region: np.ndarray) -> float:
    """Skin-tone variance heuristic: humans have warm skin tones."""
    if region.size == 0:
        return 0.0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    # skin pixels: hue 0-25, sat 30-170, val >80
    skin_mask = (
        (h < 25) & (s > 30) & (s < 170) & (v > 80)
    )
    return float(skin_mask.mean())


def _metal_score(region: np.ndarray) -> float:
    """Low-saturation + high-value areas suggest metallic surfaces."""
    if region.size == 0:
        return 0.0
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    s, v = hsv[:, :, 1].astype(float), hsv[:, :, 2].astype(float)
    metal_mask = (s < 50) & (v > 100)
    return float(metal_mask.mean())


def _edge_density(region: np.ndarray) -> float:
    """Robots typically have many sharp edges from mechanical parts."""
    if region.size == 0:
        return 0.0
    gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 80, 200)
    return float(edges.mean()) / 255.0


def _aspect_score(w: int, h: int) -> float:
    """Humans tend to be more upright (tall & narrow)."""
    if h == 0:
        return 0.0
    ratio = w / h
    # score near 0.4 (human ratio) → low robot probability
    robot_ratio_score = abs(ratio - 0.4) / 1.5
    return min(1.0, robot_ratio_score)


def classify_detection(region: np.ndarray, w: int, h: int) -> tuple[str, float, dict]:
    """
    Classify a bbox crop as Human or Robot.

    Returns
    -------
    label      : 'Human' | 'Robot'
    confidence : float 0-1
    info       : dict with sub-scores
    """
    skin   = _color_variance(region)
    metal  = _metal_score(region)
    edges  = _edge_density(region)
    aspect = _aspect_score(w, h)

    # Weighted vote
    robot_votes = (
        0.30 * (1 - skin * 5.0)   +   # less skin → robot
        0.25 * metal               +   # more metal → robot
        0.25 * edges               +   # more edges → robot
        0.20 * aspect                  # unusual aspect → robot
    )
    robot_votes = np.clip(robot_votes, 0.0, 1.0)
    human_votes = 1.0 - robot_votes

    if human_votes > robot_votes:
        label = "Human"
        conf  = float(np.clip(human_votes + np.random.uniform(-0.03, 0.03), 0.55, 0.99))
    else:
        label = "Robot"
        conf  = float(np.clip(robot_votes + np.random.uniform(-0.03, 0.03), 0.55, 0.99))

    info = {
        "skin_score":  round(skin,   3),
        "metal_score": round(metal,  3),
        "edge_density": round(edges, 3),
        "aspect_score": round(aspect, 3),
    }
    return label, conf, info


# ---------------------------------------------------------------------------
# Main Detector Class
# ---------------------------------------------------------------------------

class HumanRobotDetector:
    """
    Wraps YOLOv8 for people/object detection and applies classification logic.
    Falls back gracefully if ultralytics is not installed.
    """

    def __init__(self, model_size: str = "n", conf_threshold: float = 0.35):
        self.conf_threshold = conf_threshold
        self.model = None
        self._load_model(model_size)

    def _load_model(self, size: str):
        try:
            from ultralytics import YOLO
            self.model = YOLO(f"yolov8{size}.pt")
            print(f"[Detector] YOLOv8{size} loaded ✓")
        except Exception as e:
            print(f"[Detector] Could not load YOLO: {e}. Using fallback HOG detector.")
            self.model = None

    # ------------------------------------------------------------------
    # Low-level helpers
    # ------------------------------------------------------------------
    def _yolo_detect(self, frame: np.ndarray) -> list[Detection]:
        results = self.model(frame, conf=self.conf_threshold, verbose=False)[0]
        detections: list[Detection] = []

        for box in results.boxes:
            cls_id = int(box.cls[0])
            name   = results.names[cls_id].lower()

            # Accept persons AND robot-like classes
            is_person = (name == "person")
            is_robot  = name in (
                "robot", "android", "humanoid", "machine",
                "doll", "toy", "mannequin", "statue", "sculpture"
            )

            if not (is_person or is_robot):
                continue

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            w, h = x2 - x1, y2 - y1
            region = frame[max(0, y1):y2, max(0, x1):x2]

            if is_robot:
                label, conf, info = "Robot", float(box.conf[0]), {}
            else:
                # For persons, apply heuristic reclassification
                label, conf, info = classify_detection(region, w, h)
                # Trust YOLO a bit more for persons:
                if label == "Human":
                    conf = float(np.clip(conf * 0.6 + float(box.conf[0]) * 0.4, 0.55, 0.99))

            color = HUMAN_COLOR if label == "Human" else ROBOT_COLOR
            detections.append(Detection(label, conf, (x1, y1, x2, y2), color, info))

        return detections

    def _hog_detect(self, frame: np.ndarray) -> list[Detection]:
        """Fallback: OpenCV HOG pedestrian detector."""
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rects, weights = hog.detectMultiScale(
            gray, winStride=(8, 8), padding=(4, 4), scale=1.05
        )
        detections: list[Detection] = []
        for (x, y, w, h), weight in zip(rects, weights):
            conf = float(np.clip(weight / 3.0, 0.0, 1.0))
            if conf < self.conf_threshold:
                continue
            region = frame[y:y+h, x:x+w]
            label, cls_conf, info = classify_detection(region, w, h)
            color = HUMAN_COLOR if label == "Human" else ROBOT_COLOR
            detections.append(Detection(label, cls_conf, (x, y, x+w, y+h), color, info))
        return detections

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def detect(self, frame: np.ndarray) -> tuple[np.ndarray, list[Detection]]:
        """Run detection on a BGR frame. Returns annotated frame + detections."""
        if self.model is not None:
            detections = self._yolo_detect(frame)
        else:
            detections = self._hog_detect(frame)

        annotated = self._draw(frame.copy(), detections)
        return annotated, detections

    def detect_pil(self, pil_img: Image.Image) -> tuple[Image.Image, list[Detection]]:
        """Convenience wrapper accepting/returning PIL Images."""
        frame = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        annotated, detections = self.detect(frame)
        return Image.fromarray(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)), detections

    def detect_video_frame(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, list[Detection]]:
        return self.detect(frame_bgr)

    # ------------------------------------------------------------------
    # Visualisation
    # ------------------------------------------------------------------
    @staticmethod
    def _draw(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
        overlay = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = det.color

            # Semi-transparent filled rect
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        frame = cv2.addWeighted(overlay, 0.15, frame, 0.85, 0)

        for det in detections:
            x1, y1, x2, y2 = det.bbox
            color = det.color

            # Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Corner accents
            cx = 18
            for px, py, dx, dy in [
                (x1, y1, 1, 1), (x2, y1, -1, 1),
                (x1, y2, 1, -1), (x2, y2, -1, -1)
            ]:
                cv2.line(frame, (px, py), (px + dx * cx, py), color, 3)
                cv2.line(frame, (px, py), (px, py + dy * cx), color, 3)

            # Label background
            label_text = f"{det.label}  {det.confidence:.0%}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            lx1, ly1 = x1, max(0, y1 - th - 12)
            lx2, ly2 = x1 + tw + 12, y1

            cv2.rectangle(frame, (lx1, ly1), (lx2, ly2), color, -1)
            cv2.putText(
                frame, label_text,
                (lx1 + 6, ly2 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA
            )

        return frame

    @staticmethod
    def summary_stats(detections: list[Detection]) -> dict:
        humans = [d for d in detections if d.label == "Human"]
        robots = [d for d in detections if d.label == "Robot"]
        avg_conf = (
            np.mean([d.confidence for d in detections]) if detections else 0.0
        )
        return {
            "total": len(detections),
            "humans": len(humans),
            "robots": len(robots),
            "avg_confidence": round(float(avg_conf), 3),
        }

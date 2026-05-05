"""
inference.py – image, video, and webcam inference helpers.
All drawing uses OpenCV; images are returned as base64 PNG strings.
"""

import base64
import io
import os
import time
import uuid
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from model import get_model

ROOT      = Path(__file__).parent.parent.resolve()
OUT_DIR   = ROOT / "backend" / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ─── palette per class ───────────────────────────────────────────────────────
COLORS = {
    "fire":  (0,   80, 255),    # BGR  →  vivid orange-red
    "smoke": (180, 180, 180),   # grey
}
DEFAULT_COLOR = (0, 200, 80)


def _color(label: str) -> Tuple[int, int, int]:
    return COLORS.get(label.lower(), DEFAULT_COLOR)


def _draw_boxes(frame: np.ndarray, results) -> Tuple[np.ndarray, List[Dict]]:
    """Draw YOLO bounding boxes on *frame* and return (annotated_frame, detections)."""
    detections: List[Dict] = []
    annotated = frame.copy()

    if results and results[0].boxes is not None:
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            conf  = float(box.conf[0])
            cls_i = int(box.cls[0])
            label = results[0].names.get(cls_i, str(cls_i)).lower()

            color = _color(label)
            thickness = 2

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label background
            text  = f"{label.upper()}  {conf:.0%}"
            font  = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.6
            (tw, th), bl = cv2.getTextSize(text, font, scale, thickness)
            by1 = max(y1 - th - bl - 4, 0)
            cv2.rectangle(annotated, (x1, by1), (x1 + tw + 6, y1), color, -1)
            cv2.putText(annotated, text, (x1 + 3, y1 - bl - 2),
                        font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

            detections.append({
                "label":      label,
                "confidence": round(conf, 4),
                "bbox":       [x1, y1, x2, y2],
            })

    return annotated, detections


def _frame_to_b64(frame: np.ndarray) -> str:
    """Convert BGR OpenCV frame → base64-encoded PNG string."""
    success, buf = cv2.imencode(".png", frame)
    if not success:
        raise RuntimeError("Failed to encode frame")
    return base64.b64encode(buf.tobytes()).decode("utf-8")


# ─── Public API ──────────────────────────────────────────────────────────────

def predict_image(file_bytes: bytes, conf: float = 0.15) -> Dict:
    """
    Run detection on a single image (raw bytes).
    Returns { image_b64, detections, inference_ms }.
    """
    model = get_model()

    # Decode
    arr   = np.frombuffer(file_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Cannot decode image – unsupported format or corrupted file.")

    t0 = time.perf_counter()
    results = model.predict(frame, conf=conf, verbose=False)
    ms = round((time.perf_counter() - t0) * 1000, 1)

    annotated, detections = _draw_boxes(frame, results)

    # Save to disk (optional; useful for debugging)
    out_path = OUT_DIR / f"img_{uuid.uuid4().hex[:8]}.png"
    cv2.imwrite(str(out_path), annotated)

    return {
        "image_b64":    _frame_to_b64(annotated),
        "detections":   detections,
        "inference_ms": ms,
        "saved_to":     str(out_path),
    }


def predict_video(file_bytes: bytes, conf: float = 0.25,
                  max_frames: int = 500) -> Dict:
    """
    Run detection on every frame of an uploaded video.
    Returns { video_b64, detections_per_frame, total_ms, fps, frame_count }.
    """
    model = get_model()

    # Write to temp file (OpenCV VideoCapture needs a file path)
    tmp = OUT_DIR / f"tmp_{uuid.uuid4().hex[:8]}.mp4"
    tmp.write_bytes(file_bytes)

    cap = cv2.VideoCapture(str(tmp))
    if not cap.isOpened():
        tmp.unlink(missing_ok=True)
        raise ValueError("Cannot open video – unsupported format.")

    orig_fps  = cap.get(cv2.CAP_PROP_FPS) or 25.0
    width     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    out_path = OUT_DIR / f"vid_{uuid.uuid4().hex[:8]}.mp4"
    # fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
    fourcc = cv2.VideoWriter_fourcc(*"avc1")
    writer   = cv2.VideoWriter(str(out_path), fourcc, orig_fps, (width, height))

    all_detections: List[List[Dict]] = []
    frame_idx = 0
    t0 = time.perf_counter()

    while frame_idx < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=conf, verbose=False)
        annotated, dets = _draw_boxes(frame, results)
        writer.write(annotated)
        all_detections.append(dets)
        frame_idx += 1

    cap.release()
    writer.release()
    tmp.unlink(missing_ok=True)
    total_ms = round((time.perf_counter() - t0) * 1000, 1)

    # Read back and base64 encode (only if < ~50 MB)
    video_b64 = None
    size = out_path.stat().st_size if out_path.exists() else 0
    if size < 50 * 1024 * 1024:
        video_b64 = base64.b64encode(out_path.read_bytes()).decode("utf-8")

    # Flatten stats
    total_fire  = sum(1 for frame_d in all_detections for d in frame_d if d["label"] == "fire")
    total_smoke = sum(1 for frame_d in all_detections for d in frame_d if d["label"] == "smoke")

    return {
        "video_b64":    video_b64,
        "video_url":    f"/outputs/{out_path.name}",
        "frame_count":  frame_idx,
        "total_fire_detections":  total_fire,
        "total_smoke_detections": total_smoke,
        "detections_per_frame":   all_detections,
        "total_ms":     total_ms,
        "fps":          round(orig_fps, 1),
    }


def predict_frame_bytes(jpeg_bytes: bytes, conf: float = 0.25) -> Dict:
    """
    Lightweight single-frame inference for the webcam stream.
    Returns { image_b64, detections }.
    """
    model = get_model()
    arr   = np.frombuffer(jpeg_bytes, np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"image_b64": "", "detections": []}

    results  = model.predict(frame, conf=conf, verbose=False)
    annotated, detections = _draw_boxes(frame, results)

    return {
        "image_b64":  _frame_to_b64(annotated),
        "detections": detections,
    }

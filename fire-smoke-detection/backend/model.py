"""
model.py – singleton YOLO model loader.
Loads model/best.pt if available, otherwise falls back to
the pretrained YOLOv8n (COCO) so the server always starts.
"""

from pathlib import Path
from ultralytics import YOLO
import os

ROOT = Path(__file__).parent.parent.resolve()
_CUSTOM  = ROOT / "model" / "best.pt"
_DEFAULT = "yolov8n.pt"          # auto-downloaded by Ultralytics if missing

_model = None          # module-level singleton


def get_model() -> YOLO:
    global _model
    if _model is None:
        weights = str(_CUSTOM) if _CUSTOM.exists() else _DEFAULT
        print(f"[model] Loading weights: {weights}")
        _model = YOLO(weights)
        # Force a dummy forward pass to warm up CUDA / MPS
        try:
            import numpy as np
            dummy = np.zeros((640, 640, 3), dtype="uint8")
            _model.predict(dummy, verbose=False)
        except Exception:
            pass
        source = "custom (trained)" if _CUSTOM.exists() else "pretrained YOLOv8n (COCO)"
        print(f"[model] Ready — {source}")
    return _model


def reload_model():
    """Force reload (call after training finishes)."""
    global _model
    _model = None
    return get_model()

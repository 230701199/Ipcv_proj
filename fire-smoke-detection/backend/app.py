"""
app.py – Fire & Smoke Detection  Flask API
==========================================
Endpoints:
  POST /predict-image      multipart/form-data  file=<image>
  POST /predict-video      multipart/form-data  file=<video>
  POST /predict-webcam     application/json     { "frame": "<base64 JPEG>" }
  GET  /health
  GET  /outputs/<filename> serve processed files
"""

import os
import sys
from pathlib import Path

# ── make sure backend/ is on sys.path ───────────────────────────────────────
BACKEND_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BACKEND_DIR))

from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

import inference   # our inference module

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}})

app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024   # 200 MB upload limit

OUTPUTS_DIR = BACKEND_DIR / "outputs"
OUTPUTS_DIR.mkdir(exist_ok=True)

ALLOWED_IMG = {"png", "jpg", "jpeg", "gif", "bmp", "webp"}
ALLOWED_VID = {"mp4", "avi", "mov", "mkv", "webm"}


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


# ─── Health check ────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    return jsonify({"status": "ok", "model": "loaded"})


# ─── Image prediction ────────────────────────────────────────────────────────
@app.post("/predict-image")
def predict_image():
    if "file" not in request.files:
        return jsonify({"error": "No file field in request"}), 400

    f = request.files["file"]
    if not f.filename or _ext(f.filename) not in ALLOWED_IMG:
        return jsonify({"error": "Unsupported image format"}), 400

    conf = float(request.form.get("conf", 0.25))

    try:
        result = inference.predict_image(f.read(), conf=conf)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Video prediction ────────────────────────────────────────────────────────
@app.post("/predict-video")
def predict_video():
    if "file" not in request.files:
        return jsonify({"error": "No file field in request"}), 400

    f = request.files["file"]
    if not f.filename or _ext(f.filename) not in ALLOWED_VID:
        return jsonify({"error": "Unsupported video format"}), 400

    conf      = float(request.form.get("conf", 0.25))
    max_frames = int(request.form.get("max_frames", 300))

    try:
        result = inference.predict_video(f.read(), conf=conf, max_frames=max_frames)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Webcam single-frame prediction ─────────────────────────────────────────
@app.post("/predict-webcam")
def predict_webcam():
    """Accepts { frame: "<base64 JPEG>" } and returns annotated frame."""
    import base64

    data = request.get_json(silent=True) or {}
    b64  = data.get("frame", "")
    if not b64:
        return jsonify({"error": "Missing 'frame' field"}), 400

    conf = float(data.get("conf", 0.25))

    try:
        # strip data-uri prefix if present
        if "," in b64:
            b64 = b64.split(",", 1)[1]
        jpeg_bytes = base64.b64decode(b64)
        result = inference.predict_frame_bytes(jpeg_bytes, conf=conf)
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 500


# ─── Serve output files ──────────────────────────────────────────────────────
@app.get("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(str(OUTPUTS_DIR), secure_filename(filename))


# ─── Entry point ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("DEBUG", "false").lower() == "true"
    print(f"\n🔥  Fire & Smoke Detection API  →  http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=debug)

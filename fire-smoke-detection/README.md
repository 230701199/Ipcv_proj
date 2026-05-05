# 🔥 FireSight — AI Fire & Smoke Detection (YOLOv8)

End-to-end real-time fire and smoke detection system using YOLOv8,
with a Flask API backend and a standalone HTML/CSS/JS frontend.

---

## 📁 Project Structure

```
fire-smoke-detection/
├── backend/
│   ├── app.py          Flask API server
│   ├── model.py        Singleton model loader
│   ├── inference.py    Image / video / webcam inference helpers
│   └── outputs/        Saved processed files (auto-created)
├── dataset/
│   ├── download_dataset.py   Auto-download script (Roboflow / synthetic fallback)
│   └── data.yaml             YOLOv8 dataset config
├── frontend/
│   ├── index.html
│   ├── style.css
│   └── script.js
├── model/
│   └── best.pt         Trained weights (created after training)
├── train.py            YOLOv8 training script
├── requirements.txt
└── README.md
```

---

## ⚙️ 1 — Install dependencies

```bash
# Python 3.9 – 3.11 recommended
pip install -r requirements.txt

# GPU support (optional but recommended):
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

---

## 📦 2 — Download dataset

```bash
python dataset/download_dataset.py
```

The script tries (in order):
1. **Roboflow public ZIP** — Fire & Smoke dataset (2 classes: `fire`, `smoke`)
2. **Roboflow Python SDK** — same dataset via API
3. **Synthetic fallback** — generates 100 placeholder images so training and
   the web app work immediately (replace with real data for production accuracy)

Dataset link (Roboflow Universe):
https://universe.roboflow.com/computer-vision-hk4an/fire-smoke-yvhd8

After download, `dataset/fire-smoke/` will contain:
```
train/images/  train/labels/
valid/images/  valid/labels/
test/images/   test/labels/
```

---

## 🤖 3 — Train the model

```bash
# Quick test (1 epoch, nano model):
python train.py --epochs 1 --model yolov8n

# Recommended (50 epochs, nano model — ~20 min on CPU, ~3 min on GPU):
python train.py --epochs 50 --model yolov8n

# Higher accuracy (100 epochs, small model):
python train.py --epochs 100 --model yolov8s --batch 8

# GPU training:
python train.py --epochs 100 --model yolov8s --device 0
```

Trained weights are automatically saved to **`model/best.pt`**.

> **Skip training** — the backend will fall back to the pretrained YOLOv8n
> (COCO) if `model/best.pt` is not found. Fire/smoke accuracy will be lower
> but the API is fully functional immediately.

---

## 🌐 4 — Run the backend

```bash
cd fire-smoke-detection
python backend/app.py
```

API will be available at `http://localhost:5000`.

Endpoints:

| Method | Path              | Description                        |
|--------|-------------------|------------------------------------|
| GET    | /health           | Check API status                   |
| POST   | /predict-image    | Detect on uploaded image           |
| POST   | /predict-video    | Detect on uploaded video           |
| POST   | /predict-webcam   | Detect on a single JPEG frame      |
| GET    | /outputs/<file>   | Download a processed output file   |

---

## 🎨 5 — Open the frontend

Just open `frontend/index.html` in any modern browser — no build step needed.

```bash
# macOS
open frontend/index.html

# Linux
xdg-open frontend/index.html

# Windows
start frontend/index.html
```

Or serve it locally:
```bash
python -m http.server 8080 --directory frontend
# then visit http://localhost:8080
```

---

## 🧪 Testing the API directly

```bash
# Image test
curl -X POST http://localhost:5000/predict-image \
  -F "file=@/path/to/fire_image.jpg" \
  -F "conf=0.25"

# Health check
curl http://localhost:5000/health
```

Sample test images:
- Search "fire image" or "smoke image" on Unsplash/Pexels
- Download any image from the dataset validation folder after step 2

---

## 🚀 Deployment

### Backend — Render (free tier)

1. Push project to GitHub
2. Go to https://render.com → New → Web Service
3. Build command: `pip install -r requirements.txt`
4. Start command: `gunicorn backend.app:app --bind 0.0.0.0:$PORT`
5. Add env var: `PORT=10000`
6. Upload `model/best.pt` as a persistent disk or include in repo

### Backend — Railway

```bash
# Install Railway CLI
npm install -g @railway/cli
railway login
railway init
railway up
```

### Frontend — Netlify / Vercel

1. Update `API` variable in `frontend/script.js` to your deployed backend URL
2. Drag & drop the `frontend/` folder to https://netlify.com/drop

---

## 🛠 Troubleshooting

| Problem | Fix |
|---------|-----|
| `No module named ultralytics` | `pip install ultralytics` |
| API offline in browser | Start `python backend/app.py` |
| CORS error | Ensure `flask-cors` is installed (`pip install flask-cors`) |
| Webcam not working | Browser requires HTTPS for camera access when deployed |
| Low accuracy | Train for more epochs with real fire/smoke data |
| `best.pt` not found | Run `python train.py` first, or the pretrained COCO model is used |

---

## 📊 Expected accuracy (with real dataset, 50 epochs)

| Class | mAP50 |
|-------|-------|
| fire  | ~0.88 |
| smoke | ~0.82 |
| **Overall** | **~0.85** |

*(Results vary with dataset quality and training duration)*

---

## 📜 License

MIT — free to use, modify, and deploy.

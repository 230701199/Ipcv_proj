#!/usr/bin/env python3
"""
Fire & Smoke Detection — YOLOv8 Training Script
================================================
Usage:
    python train.py                         # default 50 epochs, yolov8n
    python train.py --epochs 100 --model yolov8s
    python train.py --epochs 1  --model yolov8n   # quick smoke-test

The trained weights are automatically copied to model/best.pt
"""

import argparse
import shutil
import sys
from pathlib import Path

# ─── resolve project root ────────────────────────────────────────────────────
ROOT = Path(__file__).parent.resolve()
DATA_YAML = ROOT / "dataset" / "data.yaml"
MODEL_OUT  = ROOT / "model" / "best.pt"


def patch_data_yaml() -> Path:
    """
    Rewrite data.yaml with absolute paths so Ultralytics finds the images
    regardless of the working directory.
    """
    import yaml

    with open(DATA_YAML) as f:
        cfg = yaml.safe_load(f)

    dataset_root = (ROOT / "dataset").resolve()
    cfg["path"] = str(dataset_root)

    patched = ROOT / "dataset" / "data_abs.yaml"
    with open(patched, "w") as f:
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)
    return patched


def train(epochs: int, model_size: str, batch: int, imgsz: int, device: str):
    try:
        from ultralytics import YOLO
    except ImportError:
        print("Installing ultralytics …")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "ultralytics", "-q"])
        from ultralytics import YOLO

    # ── sanity-check dataset ─────────────────────────────────────
    train_imgs = list((ROOT / "dataset" / "train" / "images").glob("*.*"))
    if not train_imgs:
        print("\n⚠  No training images found. Running dataset download first …\n")
        import subprocess
        subprocess.check_call([sys.executable, str(ROOT / "dataset" / "download_dataset.py")])

    data_yaml = patch_data_yaml()

    # ── load model ───────────────────────────────────────────────
    weights = f"{model_size}.pt"      # e.g. yolov8n.pt — downloaded automatically
    print(f"\n🔥  Starting training: model={weights}  epochs={epochs}  batch={batch}")
    model = YOLO(weights)

    # ── train ────────────────────────────────────────────────────
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(ROOT / "runs"),
        name="fire_smoke",
        exist_ok=True,
        patience=20,
        save=True,
        plots=True,
        workers=0,          # safe on Windows/Mac
        cache=False,
    )

    # ── copy best weights to model/ ──────────────────────────────
    best_src = ROOT / "runs" / "fire_smoke" / "weights" / "best.pt"
    if best_src.exists():
        MODEL_OUT.parent.mkdir(exist_ok=True)
        shutil.copy(best_src, MODEL_OUT)
        print(f"\n✅  Training complete. Best weights → {MODEL_OUT}")
    else:
        # sometimes Ultralytics saves to detect/fire_smoke
        for candidate in (ROOT / "runs").rglob("best.pt"):
            MODEL_OUT.parent.mkdir(exist_ok=True)
            shutil.copy(candidate, MODEL_OUT)
            print(f"\n✅  Weights copied from {candidate} → {MODEL_OUT}")
            break
        else:
            print("\n⚠  Could not locate best.pt. Check runs/ directory.")

    # ── quick validation ─────────────────────────────────────────
    print("\nRunning validation …")
    val_model = YOLO(str(MODEL_OUT))
    val_model.val(data=str(data_yaml), imgsz=imgsz, device=device)


def cli():
    parser = argparse.ArgumentParser(description="Train YOLOv8 fire/smoke detector")
    parser.add_argument("--epochs", type=int,   default=50)
    parser.add_argument("--model",  type=str,   default="yolov8n",
                        choices=["yolov8n", "yolov8s", "yolov8m", "yolov8l", "yolov8x"])
    parser.add_argument("--batch",  type=int,   default=16)
    parser.add_argument("--imgsz",  type=int,   default=640)
    parser.add_argument("--device", type=str,   default="",
                        help="'' = auto, 'cpu', '0' = GPU 0")
    args = parser.parse_args()
    train(args.epochs, args.model, args.batch, args.imgsz, args.device)


if __name__ == "__main__":
    cli()

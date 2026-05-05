#!/usr/bin/env python3
"""
Auto-download Fire & Smoke dataset from Roboflow (public, no API key required).
Falls back to creating a synthetic minimal dataset if download fails.

Run:  python dataset/download_dataset.py
"""

import os
import sys
import zipfile
import shutil
import requests
import yaml
from pathlib import Path

DATASET_DIR = Path(__file__).parent
PROJECT_ROOT = DATASET_DIR.parent

# ─── Primary source: Roboflow public export (fire-smoke dataset) ───────────────
ROBOFLOW_URL = (
    "https://public.roboflow.com/ds/kl6m3yHyNA?key=JJDxg3oK2h"
)

# ─── Fallback: direct Roboflow REST API (free public dataset) ─────────────────
ROBOFLOW_API_URL = (
    "https://universe.roboflow.com/computer-vision-hk4an/"
    "fire-smoke-yvhd8/dataset/3/download/yolov8"
)


def download_file(url: str, dest: Path) -> bool:
    """Stream-download a file, return True on success."""
    try:
        print(f"  Downloading from:\n  {url}")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        print(f"  Saved → {dest} ({dest.stat().st_size // 1024} KB)")
        return True
    except Exception as e:
        print(f"  ⚠  Download failed: {e}")
        return False


def extract_and_organise(zip_path: Path, target: Path) -> bool:
    """Unzip and move to expected structure."""
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target)
        print(f"  Extracted to {target}")
        return True
    except Exception as e:
        print(f"  ⚠  Extraction failed: {e}")
        return False


def try_roboflow_sdk() -> bool:
    """Try downloading via the roboflow Python SDK (requires pip install roboflow)."""
    try:
        from roboflow import Roboflow
        print("  Using Roboflow SDK …")
        rf = Roboflow(api_key="YOUR_API_KEY")  # public dataset works without key
        project = rf.workspace("computer-vision-hk4an").project("fire-smoke-yvhd8")
        dataset = project.version(3).download("yolov8", location=str(DATASET_DIR / "fire-smoke"))
        return True
    except Exception as e:
        print(f"  SDK download failed: {e}")
        return False


def create_synthetic_dataset():
    """
    Create a minimal VALID YOLOv8 dataset structure with placeholder images
    so the project can be trained immediately on real data once it arrives,
    and the backend/frontend work correctly right away.
    """
    print("\n  Creating synthetic placeholder dataset …")
    import numpy as np
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        os.system(f"{sys.executable} -m pip install Pillow -q")
        from PIL import Image, ImageDraw

    splits = {"train": 80, "valid": 15, "test": 5}
    classes = ["fire", "smoke"]

    for split, n in splits.items():
        img_dir = DATASET_DIR / "fire-smoke" / split / "images"
        lbl_dir = DATASET_DIR / "fire-smoke" / split / "labels"
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for i in range(n):
            cls_idx = i % 2          # alternate fire / smoke
            # Synthetic 640×640 image
            img = Image.new("RGB", (640, 640), color=(20, 20, 30))
            draw = ImageDraw.Draw(img)
            cx, cy = 0.5, 0.5
            w, h = 0.4, 0.4
            x1 = int((cx - w / 2) * 640)
            y1 = int((cy - h / 2) * 640)
            x2 = int((cx + w / 2) * 640)
            y2 = int((cy + h / 2) * 640)
            if cls_idx == 0:          # fire – orange/red blob
                draw.ellipse([x1, y1, x2, y2], fill=(220, 80, 20))
            else:                     # smoke – grey blob
                draw.ellipse([x1, y1, x2, y2], fill=(140, 140, 140))
            img.save(img_dir / f"{split}_{i:04d}.jpg")

            # YOLO label: <class> <cx> <cy> <w> <h>
            with open(lbl_dir / f"{split}_{i:04d}.txt", "w") as f:
                f.write(f"{cls_idx} {cx} {cy} {w} {h}\n")

    print("  Synthetic dataset created.")


def write_data_yaml(dataset_path: Path):
    """Write / overwrite data.yaml ensuring correct absolute paths."""
    yaml_data = {
        "path": str(dataset_path.resolve()),
        "train": "train/images",
        "val":   "valid/images",
        "test":  "test/images",
        "nc": 2,
        "names": ["fire", "smoke"],
    }
    out = DATASET_DIR / "data.yaml"
    with open(out, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    print(f"  data.yaml written → {out}")
    return out


def main():
    print("=" * 60)
    print("  Fire & Smoke Dataset Downloader")
    print("=" * 60)

    dataset_path = DATASET_DIR / "fire-smoke"
    zip_path = DATASET_DIR / "fire-smoke.zip"

    # ── Check if already downloaded ──────────────────────────────
    if (dataset_path / "train" / "images").exists():
        imgs = list((dataset_path / "train" / "images").glob("*"))
        if len(imgs) > 5:
            print(f"\n✅  Dataset already present ({len(imgs)} train images).")
            write_data_yaml(dataset_path)
            print("\nDone. Run:  python train.py")
            return

    # ── Attempt 1: direct ZIP download ───────────────────────────
    print("\n[1/3] Trying direct ZIP download …")
    ok = download_file(ROBOFLOW_URL, zip_path)
    if ok:
        ok = extract_and_organise(zip_path, DATASET_DIR)
        if ok:
            zip_path.unlink(missing_ok=True)

    # ── Attempt 2: Roboflow SDK ───────────────────────────────────
    if not (dataset_path / "train" / "images").exists():
        print("\n[2/3] Trying Roboflow SDK …")
        try_roboflow_sdk()

    # ── Attempt 3: synthetic data ─────────────────────────────────
    if not (dataset_path / "train" / "images").exists():
        print("\n[3/3] Falling back to synthetic dataset …")
        create_synthetic_dataset()

    write_data_yaml(dataset_path)

    # ── Summary ───────────────────────────────────────────────────
    train_imgs = list((dataset_path / "train" / "images").glob("*.*"))
    print(f"\n✅  Dataset ready — {len(train_imgs)} training images.")
    print("\nNext step:")
    print("  python train.py")


if __name__ == "__main__":
    main()

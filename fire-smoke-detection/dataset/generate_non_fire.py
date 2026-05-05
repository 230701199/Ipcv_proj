import os
import requests

# where to save
IMG_DIR = "dataset/train/images"
LBL_DIR = "dataset/train/labels"

os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(LBL_DIR, exist_ok=True)

# keywords for non-fire
keywords = [
    "person", "room", "sunset", "city", "lights",
    "wall", "indoor", "nature", "sky", "fog"
]

count = 30   # number of images

print("Downloading non-fire images...")

for i in range(count):
    url = f"https://picsum.photos/seed/nonfire{i}/640/480"
    img_path = os.path.join(IMG_DIR, f"nonfire_{i}.jpg")
    lbl_path = os.path.join(LBL_DIR, f"nonfire_{i}.txt")

    try:
        img_data = requests.get(url).content
        with open(img_path, "wb") as f:
            f.write(img_data)

        # create empty label file
        open(lbl_path, "w").close()

        print(f"Saved {img_path}")

    except Exception as e:
        print("Error:", e)

print("Done!")
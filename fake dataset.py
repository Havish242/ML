import os
import numpy as np
from PIL import Image
import pandas as pd

# Create folders
folders = [
    "train/images", "train/masks",
    "val/images", "val/masks",
    "preds"
]
for f in folders:
    os.makedirs(f, exist_ok=True)

# Function to make a simple RGB image and a binary mask
def make_tile(tile_id, out_img, out_mask):
    img = np.zeros((128,128,3), dtype=np.uint8)
    mask = np.zeros((128,128), dtype=np.uint8)

    # draw a random rectangle
    x1, y1 = np.random.randint(10,60), np.random.randint(10,60)
    x2, y2 = x1 + np.random.randint(20,60), y1 + np.random.randint(20,60)
    img[y1:y2, x1:x2] = [255,0,0]     # red square
    mask[y1:y2, x1:x2] = 255          # white mask

    Image.fromarray(img).save(out_img)
    Image.fromarray(mask).save(out_mask)

# Make 10 training tiles
for i in range(1,11):
    make_tile(
        f"tile_{i:03d}",
        f"train/images/tile_{i:03d}.png",
        f"train/masks/tile_{i:03d}.png"
    )

# Make 5 validation tiles
for i in range(11,16):
    make_tile(
        f"tile_{i:03d}",
        f"val/images/tile_{i:03d}.png",
        f"val/masks/tile_{i:03d}.png"
    )

# Fake prediction maps (random probabilities)
for i in range(1,16):
    arr = np.random.rand(128,128).astype("float32")
    np.save(f"preds/tile_{i:03d}.npy", arr)

# Metadata CSV
rows = []
for i in range(1,16):
    rows.append({
        "tile_id": f"tile_{i:03d}",
        "impact_score": np.random.uniform(0,5),
        "population": np.random.randint(100,2000),
        "elevation": np.random.randint(0,100)
    })

df = pd.DataFrame(rows)
df.to_csv("metadata.csv", index=False)

print("✅ Fake dataset created!")

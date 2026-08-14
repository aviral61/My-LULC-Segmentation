import glob
import rasterio
import numpy as np

mask_files = glob.glob("data/processed/masks/*.tif")

print("Total masks:", len(mask_files))

class_counts = {}

for i, mask_file in enumerate(mask_files):
    with rasterio.open(mask_file) as src:
        mask = src.read(1)

    classes, counts = np.unique(mask, return_counts=True)

    for cls, count in zip(classes, counts):
        cls = int(cls)
        class_counts[cls] = class_counts.get(cls, 0) + int(count)

    if (i + 1) % 1000 == 0:
        print(f"Checked {i + 1}/{len(mask_files)} masks")

print("\n===== DATASET CLASS DISTRIBUTION =====")

for cls in sorted(class_counts):
    print(f"Class {cls}: {class_counts[cls]:,} pixels")

print("\nClasses found:", sorted(class_counts.keys()))
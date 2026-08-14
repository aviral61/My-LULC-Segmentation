import rasterio
import numpy as np
import glob


MASK_DIR = "data/processed/masks"

NUM_CLASSES = 5


class_counts = np.zeros(NUM_CLASSES, dtype=np.int64)


mask_files = glob.glob(
    MASK_DIR + "/*.tif"
)


print("Calculating class weights...")
print("Masks:", len(mask_files))


for i, mask_file in enumerate(mask_files):

    with rasterio.open(mask_file) as src:

        mask = src.read(1)

    counts = np.bincount(
        mask.flatten(),
        minlength=NUM_CLASSES
    )

    class_counts += counts

    if (i + 1) % 1000 == 0:

        print(
            f"Processed {i + 1}/{len(mask_files)} masks"
        )


print()
print("====================================")
print("CLASS COUNTS")
print("====================================")

for class_id in range(NUM_CLASSES):

    print(
        f"Class {class_id}: "
        f"{class_counts[class_id]:,}"
    )


# ==========================================
# Calculate frequencies
# ==========================================

total_pixels = class_counts.sum()

class_frequencies = (
    class_counts / total_pixels
)


print()
print("====================================")
print("CLASS FREQUENCIES")
print("====================================")

for class_id in range(NUM_CLASSES):

    print(
        f"Class {class_id}: "
        f"{class_frequencies[class_id]:.6f}"
    )


# ==========================================
# Calculate inverse-frequency weights
# ==========================================

weights = 1.0 / (
    class_frequencies + 1e-8
)


# Normalize weights
weights = weights / weights.mean()


print()
print("====================================")
print("CLASS WEIGHTS")
print("====================================")

for class_id in range(NUM_CLASSES):

    print(
        f"Class {class_id}: "
        f"{weights[class_id]:.4f}"
    )


# ==========================================
# Save weights
# ==========================================

np.save(
    "data/class_weights.npy",
    weights
)


print()
print("Class weights saved to:")
print("data/class_weights.npy")
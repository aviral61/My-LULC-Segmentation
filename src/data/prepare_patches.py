import os
import rasterio
import numpy as np


IMAGE_DIR = "data/raw/images"
MASK_DIR = "data/raw/masks"

OUTPUT_IMAGE_DIR = "data/processed/images"
OUTPUT_MASK_DIR = "data/processed/masks"

PATCH_SIZE = 256


def create_patches():

    os.makedirs(OUTPUT_IMAGE_DIR, exist_ok=True)
    os.makedirs(OUTPUT_MASK_DIR, exist_ok=True)

    image_files = sorted(
        f for f in os.listdir(IMAGE_DIR)
        if f.endswith(".tif")
    )

    print("Images found:", len(image_files))

    total_patches = 0

    for image_file in image_files:

        image_path = os.path.join(
            IMAGE_DIR,
            image_file
        )

        mask_path = os.path.join(
            MASK_DIR,
            image_file
        )

        if not os.path.exists(mask_path):
            print("Mask missing:", image_file)
            continue

        with rasterio.open(image_path) as src:
            image = src.read()

        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        height, width = mask.shape

        print(
            f"Processing {image_file}: "
            f"{width}x{height}"
        )

        patch_number = 0

        for y in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):

            for x in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):

                image_patch = image[
                    :,
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                mask_patch = mask[
                    y:y + PATCH_SIZE,
                    x:x + PATCH_SIZE
                ]

                # Skip completely empty/background patches
                if np.all(mask_patch == 0):
                    continue

                output_name = (
                    f"{os.path.splitext(image_file)[0]}"
                    f"_patch_{patch_number}.tif"
                )

                image_output_path = os.path.join(
                    OUTPUT_IMAGE_DIR,
                    output_name
                )

                mask_output_path = os.path.join(
                    OUTPUT_MASK_DIR,
                    output_name
                )

                # Save image patch
                with rasterio.open(
                    image_output_path,
                    "w",
                    driver="GTiff",
                    height=PATCH_SIZE,
                    width=PATCH_SIZE,
                    count=3,
                    dtype=image.dtype
                ) as dst:

                    dst.write(image_patch)

                # Save mask patch
                with rasterio.open(
                    mask_output_path,
                    "w",
                    driver="GTiff",
                    height=PATCH_SIZE,
                    width=PATCH_SIZE,
                    count=1,
                    dtype=mask_patch.dtype
                ) as dst:

                    dst.write(mask_patch, 1)

                patch_number += 1
                total_patches += 1

        print(f"Patches created: {patch_number}")

    print("\nPatch generation completed.")
    print("Total patches:", total_patches)


if __name__ == "__main__":
    create_patches()
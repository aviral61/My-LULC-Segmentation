from pathlib import Path
import random
import csv


IMAGE_DIR = Path("data/processed/images")
MASK_DIR = Path("data/processed/masks")
SPLIT_DIR = Path("data/splits")

SPLIT_DIR.mkdir(parents=True, exist_ok=True)


# Make the split reproducible
random.seed(42)


# --------------------------------------------------
# 1. Find all image patches
# --------------------------------------------------

image_files = sorted(IMAGE_DIR.glob("*.tif"))

print("Total image patches:", len(image_files))


# --------------------------------------------------
# 2. Group patches according to original image
# --------------------------------------------------

groups = {}

for image_path in image_files:

    # Example:
    # M-33-20-D-c-4-2_patch_0.tif
    #
    # Original image:
    # M-33-20-D-c-4-2

    name = image_path.stem

    original_name = name.rsplit("_patch_", 1)[0]

    if original_name not in groups:
        groups[original_name] = []

    groups[original_name].append(image_path)


print("Original images:", len(groups))


# --------------------------------------------------
# 3. Shuffle original images
# --------------------------------------------------

original_images = list(groups.keys())

random.shuffle(original_images)


# --------------------------------------------------
# 4. Create 70/15/15 split
# --------------------------------------------------

total = len(original_images)

train_count = round(total * 0.70)

validation_count = round(total * 0.15)


train_sources = original_images[
    :train_count
]

validation_sources = original_images[
    train_count:
    train_count + validation_count
]

test_sources = original_images[
    train_count + validation_count:
]


print()
print("===== SOURCE IMAGE SPLIT =====")

print(
    "Train source images:",
    len(train_sources)
)

print(
    "Validation source images:",
    len(validation_sources)
)

print(
    "Test source images:",
    len(test_sources)
)


# --------------------------------------------------
# 5. Create CSV files
# --------------------------------------------------

def create_csv(source_list, filename):

    rows = []

    for source in source_list:

        for image_path in groups[source]:

            mask_path = MASK_DIR / image_path.name

            if not mask_path.exists():

                print(
                    "WARNING: Missing mask:",
                    mask_path
                )

                continue

            rows.append(
                [
                    str(image_path),
                    str(mask_path),
                    source
                ]
            )


    csv_path = SPLIT_DIR / filename


    with open(
        csv_path,
        "w",
        newline=""
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            [
                "image",
                "mask",
                "source"
            ]
        )

        writer.writerows(rows)


    print(
        f"{filename}: {len(rows)} patches"
    )


# --------------------------------------------------
# 6. Generate splits
# --------------------------------------------------

create_csv(
    train_sources,
    "train.csv"
)

create_csv(
    validation_sources,
    "val.csv"
)

create_csv(
    test_sources,
    "test.csv"
)


print()
print("Dataset splitting completed.")
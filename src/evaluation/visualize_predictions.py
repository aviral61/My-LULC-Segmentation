import sys
import os

import torch
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader


# ==========================================
# ADD PROJECT DIRECTORIES
# ==========================================

sys.path.insert(0, "src/data")
sys.path.insert(0, "src/models")


# ==========================================
# IMPORTS
# ==========================================

from dataset import LULCDataset
from unet import UNet


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = 256

NUM_CLASSES = 5

BATCH_SIZE = 1

DEVICE = torch.device("cpu")

MODEL_PATH = "models/unet_best.pth"

TEST_PATH = "data/splits/test.csv"

OUTPUT_DIR = "outputs/predictions"

NUM_SAMPLES = 10


# ==========================================
# CREATE OUTPUT DIRECTORY
# ==========================================

os.makedirs(
    OUTPUT_DIR,
    exist_ok=True
)


# ==========================================
# CLASS NAMES
# ==========================================
#
# Change these names later if you have the
# actual meaning of classes 0-4.
#

CLASS_NAMES = {
    0: "Class 0",
    1: "Class 1",
    2: "Class 2",
    3: "Class 3",
    4: "Class 4"
}


# ==========================================
# PRINT CONFIGURATION
# ==========================================

print()
print("==========================================")
print("LULC PREDICTION VISUALIZATION")
print("==========================================")

print("Device:", DEVICE)

print("Model:", MODEL_PATH)

print("Test dataset:", TEST_PATH)

print("Number of samples:", NUM_SAMPLES)

print("Output directory:", OUTPUT_DIR)

print()


# ==========================================
# LOAD TEST DATASET
# ==========================================

print("Loading test dataset...")

test_dataset = LULCDataset(
    TEST_PATH
)

print(
    "Test samples:",
    len(test_dataset)
)


# ==========================================
# CREATE DATALOADER
# ==========================================

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)


# ==========================================
# CREATE MODEL
# ==========================================

print()
print("Creating U-Net...")

model = UNet(
    in_channels=3,
    num_classes=NUM_CLASSES
)

model = model.to(DEVICE)


# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("Loading trained model...")

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=DEVICE
    )
)

model.eval()

print("Model loaded successfully.")


# ==========================================
# GENERATE PREDICTIONS
# ==========================================

print()
print("==========================================")
print("GENERATING PREDICTIONS")
print("==========================================")
print()


with torch.no_grad():

    for sample_index, (images, masks) in enumerate(test_loader):

        # ----------------------------------
        # Stop after requested samples
        # ----------------------------------

        if sample_index >= NUM_SAMPLES:
            break

        # ----------------------------------
        # Move image to device
        # ----------------------------------

        images = images.to(DEVICE)

        masks = masks.to(DEVICE)

        # ----------------------------------
        # Model prediction
        # ----------------------------------

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        # ----------------------------------
        # Convert tensors to NumPy
        # ----------------------------------

        image = images[0].cpu().numpy()

        mask = masks[0].cpu().numpy()

        prediction = predictions[0].cpu().numpy()

        # ----------------------------------
        # Convert image from:
        #
        # (Channels, Height, Width)
        #
        # to:
        #
        # (Height, Width, Channels)
        # ----------------------------------

        image = np.transpose(
            image,
            (1, 2, 0)
        )

        # ----------------------------------
        # Normalize image for visualization
        # ----------------------------------

        image_min = image.min()

        image_max = image.max()

        if image_max > image_min:

            image = (
                image - image_min
            ) / (
                image_max - image_min
            )

        else:

            image = np.zeros_like(image)

        # ----------------------------------
        # Create figure
        # ----------------------------------

        fig, axes = plt.subplots(
            1,
            3,
            figsize=(15, 5)
        )

        # ----------------------------------
        # Original image
        # ----------------------------------

        axes[0].imshow(image)

        axes[0].set_title(
            "Original Image"
        )

        axes[0].axis("off")

        # ----------------------------------
        # Ground truth
        # ----------------------------------

        axes[1].imshow(
            mask,
            vmin=0,
            vmax=NUM_CLASSES - 1
        )

        axes[1].set_title(
            "Ground Truth"
        )

        axes[1].axis("off")

        # ----------------------------------
        # Prediction
        # ----------------------------------

        axes[2].imshow(
            prediction,
            vmin=0,
            vmax=NUM_CLASSES - 1
        )

        axes[2].set_title(
            "Prediction"
        )

        axes[2].axis("off")

        # ----------------------------------
        # Overall title
        # ----------------------------------

        fig.suptitle(
            f"LULC Segmentation - Sample {sample_index + 1}"
        )

        # ----------------------------------
        # Save figure
        # ----------------------------------

        output_path = os.path.join(
            OUTPUT_DIR,
            f"prediction_{sample_index + 1:02d}.png"
        )

        plt.savefig(
            output_path,
            dpi=150,
            bbox_inches="tight"
        )

        plt.close(fig)

        print(
            f"Saved: {output_path}"
        )


# ==========================================
# COMPLETE
# ==========================================

print()
print("==========================================")
print("VISUALIZATION COMPLETED")
print("==========================================")

print(
    "Saved predictions:",
    OUTPUT_DIR
)

print()
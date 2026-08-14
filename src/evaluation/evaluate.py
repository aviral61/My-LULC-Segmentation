import sys
import os
import torch
import numpy as np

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

BATCH_SIZE = 4

DEVICE = torch.device("cpu")

MODEL_PATH = "models/unet_best.pth"

TEST_PATH = "data/splits/test.csv"


# ==========================================
# CLASS NAMES
# ==========================================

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
print("LULC MODEL EVALUATION")
print("==========================================")

print("Device:", DEVICE)
print("Image size:", IMAGE_SIZE)
print("Number of classes:", NUM_CLASSES)
print("Batch size:", BATCH_SIZE)
print("Model:", MODEL_PATH)
print("Test dataset:", TEST_PATH)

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
# CREATE TEST DATALOADER
# ==========================================

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    "Test batches:",
    len(test_loader)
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
# CONFUSION MATRIX
# ==========================================

confusion_matrix = np.zeros(
    (NUM_CLASSES, NUM_CLASSES),
    dtype=np.int64
)


# ==========================================
# EVALUATION
# ==========================================

print()
print("==========================================")
print("STARTING EVALUATION")
print("==========================================")
print()

total_pixels = 0

correct_pixels = 0


with torch.no_grad():

    for batch_index, (images, masks) in enumerate(test_loader):

        images = images.to(DEVICE)

        masks = masks.to(DEVICE)

        # ----------------------------------
        # Prediction
        # ----------------------------------

        outputs = model(images)

        predictions = torch.argmax(
            outputs,
            dim=1
        )

        # ----------------------------------
        # Pixel accuracy
        # ----------------------------------

        correct_pixels += (
            predictions == masks
        ).sum().item()

        total_pixels += masks.numel()

        # ----------------------------------
        # Confusion matrix
        # ----------------------------------

        predictions_np = predictions.cpu().numpy()
        masks_np = masks.cpu().numpy()

        for true_class in range(NUM_CLASSES):

            for predicted_class in range(NUM_CLASSES):

                confusion_matrix[
                    true_class,
                    predicted_class
                ] += np.sum(
                    (masks_np == true_class) &
                    (predictions_np == predicted_class)
                )

        # ----------------------------------
        # Progress
        # ----------------------------------

        if (batch_index + 1) % 100 == 0:

            print(
                f"Test Batch "
                f"{batch_index + 1}/"
                f"{len(test_loader)}"
            )


# ==========================================
# PIXEL ACCURACY
# ==========================================

pixel_accuracy = (
    correct_pixels /
    total_pixels
)


# ==========================================
# CALCULATE IoU
# ==========================================

iou_scores = []

dice_scores = []


for class_id in range(NUM_CLASSES):

    true_positive = confusion_matrix[
        class_id,
        class_id
    ]

    false_positive = (
        confusion_matrix[:, class_id].sum()
        - true_positive
    )

    false_negative = (
        confusion_matrix[class_id, :].sum()
        - true_positive
    )

    # ----------------------------------
    # IoU
    # ----------------------------------

    denominator = (
        true_positive +
        false_positive +
        false_negative
    )

    if denominator == 0:

        iou = 0.0

    else:

        iou = (
            true_positive /
            denominator
        )

    iou_scores.append(iou)

    # ----------------------------------
    # Dice
    # ----------------------------------

    dice_denominator = (
        2 * true_positive +
        false_positive +
        false_negative
    )

    if dice_denominator == 0:

        dice = 0.0

    else:

        dice = (
            2 * true_positive /
            dice_denominator
        )

    dice_scores.append(dice)


# ==========================================
# MEAN IoU
# ==========================================

mean_iou = np.mean(
    iou_scores
)


# ==========================================
# MEAN DICE
# ==========================================

mean_dice = np.mean(
    dice_scores
)


# ==========================================
# RESULTS
# ==========================================

print()
print("==========================================")
print("EVALUATION RESULTS")
print("==========================================")

print()

print(
    f"Pixel Accuracy: "
    f"{pixel_accuracy:.4f}"
)

print(
    f"Mean IoU:       "
    f"{mean_iou:.4f}"
)

print(
    f"Mean Dice:      "
    f"{mean_dice:.4f}"
)

print()

print("==========================================")
print("PER-CLASS RESULTS")
print("==========================================")

print()

for class_id in range(NUM_CLASSES):

    print(
        f"{CLASS_NAMES[class_id]}:"
    )

    print(
        f"  IoU:  "
        f"{iou_scores[class_id]:.4f}"
    )

    print(
        f"  Dice: "
        f"{dice_scores[class_id]:.4f}"
    )

    print()


# ==========================================
# CONFUSION MATRIX
# ==========================================

print("==========================================")
print("CONFUSION MATRIX")
print("==========================================")

print()

print(confusion_matrix)

print()

print("==========================================")
print("EVALUATION COMPLETED")
print("==========================================")
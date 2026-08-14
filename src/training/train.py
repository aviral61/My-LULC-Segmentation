import sys
import os
import time

import torch
import numpy as np

from torch.utils.data import DataLoader


# ==========================================
# ADD PROJECT DIRECTORIES
# ==========================================

sys.path.insert(0, "src/data")
sys.path.insert(0, "src/models")
sys.path.insert(0, "src/losses")
sys.path.insert(0, "src/training")


# ==========================================
# IMPORTS
# ==========================================

from dataset import LULCDataset
from unet import UNet
from segmentation_loss import CombinedLoss
from optimizer import create_optimizer


# ==========================================
# CONFIGURATION
# ==========================================

IMAGE_SIZE = 256

NUM_CLASSES = 5

BATCH_SIZE = 4

LEARNING_RATE = 0.0001

# Number of training epochs
EPOCHS = 5

# Use the complete small dataset
MAX_TRAIN_BATCHES = None
MAX_VAL_BATCHES = None

# CPU training
DEVICE = torch.device("cpu")

MODEL_PATH = "models/unet_best.pth"


# ==========================================
# CREATE MODEL DIRECTORY
# ==========================================

os.makedirs(
    "models",
    exist_ok=True
)


# ==========================================
# PRINT CONFIGURATION
# ==========================================

print()
print("==========================================")
print("LULC SEGMENTATION TRAINING")
print("==========================================")

print("Device:", DEVICE)
print("Image size:", IMAGE_SIZE)
print("Number of classes:", NUM_CLASSES)
print("Batch size:", BATCH_SIZE)
print("Learning rate:", LEARNING_RATE)
print("Epochs:", EPOCHS)
print("Max training batches:", MAX_TRAIN_BATCHES)
print("Max validation batches:", MAX_VAL_BATCHES)

print()


# ==========================================
# LOAD DATASETS
# ==========================================

print("Loading datasets...")

train_dataset = LULCDataset(
    "data/splits/train_small.csv"
)

val_dataset = LULCDataset(
    "data/splits/val_small.csv"
)

print(
    "Training samples:",
    len(train_dataset)
)

print(
    "Validation samples:",
    len(val_dataset)
)


# ==========================================
# CREATE DATALOADERS
# ==========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print(
    "Training batches available:",
    len(train_loader)
)

print(
    "Validation batches available:",
    len(val_loader)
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

print("U-Net created successfully.")


# ==========================================
# LOAD CLASS WEIGHTS
# ==========================================

print()
print("Loading class weights...")

class_weights = np.load(
    "data/class_weights.npy"
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print(
    "Class weights:",
    class_weights
)


# ==========================================
# CREATE LOSS FUNCTION
# ==========================================

criterion = CombinedLoss(
    class_weights=class_weights,
    num_classes=NUM_CLASSES,
    dice_weight=0.5
)

print("Loss function created.")


# ==========================================
# CREATE OPTIMIZER
# ==========================================

optimizer = create_optimizer(
    model,
    learning_rate=LEARNING_RATE
)

print("Optimizer created.")


# ==========================================
# TRAIN ONE EPOCH
# ==========================================

def train_one_epoch():

    model.train()

    running_loss = 0.0

    start_time = time.time()

    print()
    print("Starting training...")
    print()

    batches_completed = 0

    for batch_index, (images, masks) in enumerate(train_loader):

        # ----------------------------------
        # Optional batch limit
        # ----------------------------------

        if (
            MAX_TRAIN_BATCHES is not None
            and batch_index >= MAX_TRAIN_BATCHES
        ):
            break

        # ----------------------------------
        # Move data to device
        # ----------------------------------

        images = images.to(DEVICE)
        masks = masks.to(DEVICE)

        # ----------------------------------
        # Clear gradients
        # ----------------------------------

        optimizer.zero_grad()

        # ----------------------------------
        # Forward pass
        # ----------------------------------

        outputs = model(images)

        # ----------------------------------
        # Calculate loss
        # ----------------------------------

        loss = criterion(
            outputs,
            masks
        )

        # ----------------------------------
        # Backpropagation
        # ----------------------------------

        loss.backward()

        # ----------------------------------
        # Update model
        # ----------------------------------

        optimizer.step()

        # ----------------------------------
        # Store loss
        # ----------------------------------

        running_loss += loss.item()

        batches_completed += 1

        # ----------------------------------
        # Print progress
        # ----------------------------------

        if (batch_index + 1) % 100 == 0:

            print(
                f"Batch "
                f"{batch_index + 1}/"
                f"{len(train_loader)} | "
                f"Loss: {loss.item():.4f}"
            )

    total_time = time.time() - start_time

    epoch_loss = (
        running_loss /
        batches_completed
    )

    print()

    print(
        f"Training time: "
        f"{total_time:.2f} seconds"
    )

    print(
        f"Average training loss: "
        f"{epoch_loss:.4f}"
    )

    return epoch_loss


# ==========================================
# VALIDATION
# ==========================================

def validate():

    model.eval()

    running_loss = 0.0

    start_time = time.time()

    batches_completed = 0

    print()
    print("Starting validation...")
    print()

    with torch.no_grad():

        for batch_index, (images, masks) in enumerate(val_loader):

            # ----------------------------------
            # Optional batch limit
            # ----------------------------------

            if (
                MAX_VAL_BATCHES is not None
                and batch_index >= MAX_VAL_BATCHES
            ):
                break

            # ----------------------------------
            # Move data to device
            # ----------------------------------

            images = images.to(DEVICE)
            masks = masks.to(DEVICE)

            # ----------------------------------
            # Forward pass
            # ----------------------------------

            outputs = model(images)

            # ----------------------------------
            # Calculate loss
            # ----------------------------------

            loss = criterion(
                outputs,
                masks
            )

            running_loss += loss.item()

            batches_completed += 1

            # ----------------------------------
            # Print progress
            # ----------------------------------

            if (batch_index + 1) % 100 == 0:

                print(
                    f"Validation Batch "
                    f"{batch_index + 1}/"
                    f"{len(val_loader)} | "
                    f"Loss: {loss.item():.4f}"
                )

    total_time = time.time() - start_time

    validation_loss = (
        running_loss /
        batches_completed
    )

    print()

    print(
        f"Validation time: "
        f"{total_time:.2f} seconds"
    )

    print(
        f"Average validation loss: "
        f"{validation_loss:.4f}"
    )

    return validation_loss


# ==========================================
# MAIN TRAINING LOOP
# ==========================================

best_val_loss = float("inf")


for epoch in range(EPOCHS):

    print()
    print("==========================================")

    print(
        f"Epoch {epoch + 1}/{EPOCHS}"
    )

    print("==========================================")


    # --------------------------------------
    # Training
    # --------------------------------------

    train_loss = train_one_epoch()


    # --------------------------------------
    # Validation
    # --------------------------------------

    val_loss = validate()


    # --------------------------------------
    # Print results
    # --------------------------------------

    print()
    print("==========================================")
    print("EPOCH RESULTS")
    print("==========================================")

    print(
        f"Train Loss:      {train_loss:.4f}"
    )

    print(
        f"Validation Loss: {val_loss:.4f}"
    )


    # --------------------------------------
    # Save best model
    # --------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            MODEL_PATH
        )

        print()
        print("✓ Best model saved!")

        print(
            "Model path:",
            MODEL_PATH
        )


# ==========================================
# COMPLETE
# ==========================================

print()
print("==========================================")
print("TRAINING COMPLETED")
print("==========================================")

print(
    "Best validation loss:",
    best_val_loss
)

print(
    "Saved model:",
    MODEL_PATH
)

print()
print("The training pipeline is working.")
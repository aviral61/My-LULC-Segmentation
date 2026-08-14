import torch
import numpy as np

from segmentation_loss import CombinedLoss


print("Testing segmentation loss...")


# Load class weights
weights = np.load(
    "data/class_weights.npy"
)


print("Class weights:")
print(weights)


# Convert NumPy → PyTorch
weights = torch.tensor(
    weights,
    dtype=torch.float32
)


# Create loss function
criterion = CombinedLoss(
    class_weights=weights,
    num_classes=5,
    dice_weight=0.5
)


# Fake model output
logits = torch.randn(
    2,
    5,
    256,
    256
)


# Fake target masks
targets = torch.randint(
    0,
    5,
    (
        2,
        256,
        256
    )
)


# Calculate loss
loss = criterion(
    logits,
    targets
)


print()
print("===== LOSS TEST =====")

print("Logits shape :", logits.shape)

print("Targets shape:", targets.shape)

print("Loss:", loss.item())
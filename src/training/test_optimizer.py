import sys

import torch

sys.path.insert(
    0,
    "src/models"
)

from unet import UNet

from optimizer import create_optimizer


print("Creating model...")

model = UNet(
    in_channels=3,
    num_classes=5
)


print("Creating optimizer...")

optimizer = create_optimizer(
    model,
    learning_rate=0.001
)


print()
print("===== OPTIMIZER TEST =====")

print(
    "Optimizer:",
    optimizer.__class__.__name__
)

print(
    "Learning rate:",
    optimizer.param_groups[0]["lr"]
)

print(
    "Weight decay:",
    optimizer.param_groups[0]["weight_decay"]
)

print()
print("Optimizer created successfully.")
import torch
from unet import UNet


print("Creating U-Net...")

# Create the model
model = UNet(
    in_channels=3,
    num_classes=5
)

print("Model created successfully.")


# Create a fake batch of satellite images
# Batch size = 2
# Channels = 3
# Height = 256
# Width = 256

x = torch.randn(
    2,
    3,
    256,
    256
)


# Send the fake images through the model
output = model(x)


print()
print("===== MODEL TEST =====")

print("Input shape :", x.shape)
print("Output shape:", output.shape)
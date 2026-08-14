# ==========================================
# LULC SEGMENTATION CONFIGURATION
# ==========================================

# Image
IMAGE_SIZE = 256
IN_CHANNELS = 3

# LULC classes
NUM_CLASSES = 5

# Training
BATCH_SIZE = 4
LEARNING_RATE = 0.001
EPOCHS = 30

# DataLoader
NUM_WORKERS = 0

# Device
DEVICE = "cpu"

# Model
MODEL_PATH = "models/unet_best.pth"
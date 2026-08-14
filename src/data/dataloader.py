from torch.utils.data import DataLoader

from dataset import LULCDataset


# =========================================
# Create datasets
# =========================================

train_dataset = LULCDataset(
    "data/splits/train.csv"
)

val_dataset = LULCDataset(
    "data/splits/val.csv"
)

test_dataset = LULCDataset(
    "data/splits/test.csv"
)


# =========================================
# Create DataLoaders
# =========================================

train_loader = DataLoader(
    train_dataset,
    batch_size=4,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=4,
    shuffle=False,
    num_workers=0
)


# =========================================
# Display information
# =========================================

print("===================================")
print("DATALOADER TEST")
print("===================================")

print("Train samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Test samples:", len(test_dataset))

print()

print("Train batches:", len(train_loader))
print("Validation batches:", len(val_loader))
print("Test batches:", len(test_loader))


# =========================================
# Load one batch
# =========================================

images, masks = next(iter(train_loader))


print()
print("Batch information")
print("-----------------")

print("Images:", images.shape)
print("Masks:", masks.shape)

print()
print("Image dtype:", images.dtype)
print("Mask dtype:", masks.dtype)

print()
print("Mask classes:", masks.unique())
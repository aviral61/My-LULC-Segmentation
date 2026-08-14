from dataset import LULCDataset


# -----------------------------------------
# Load training dataset
# -----------------------------------------

dataset = LULCDataset(
    "data/splits/train.csv"
)


# -----------------------------------------
# Basic information
# -----------------------------------------

print("===================================")
print("LULC DATASET TEST")
print("===================================")

print("Dataset size:", len(dataset))


# -----------------------------------------
# Load first sample
# -----------------------------------------

image, mask = dataset[0]


# -----------------------------------------
# Display information
# -----------------------------------------

print()
print("Image information")
print("-----------------")

print("Shape:", image.shape)
print("Data type:", image.dtype)


print()
print("Mask information")
print("----------------")

print("Shape:", mask.shape)
print("Data type:", mask.dtype)


print()
print("Mask classes")
print("------------")

print(mask.unique())
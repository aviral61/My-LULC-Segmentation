import pandas as pd
from pathlib import Path


# ==========================================
# CONFIGURATION
# ==========================================

TRAIN_SIZE = 5000
VAL_SIZE = 1000

RANDOM_STATE = 42


# ==========================================
# PATHS
# ==========================================

train_path = Path(
    "data/splits/train.csv"
)

val_path = Path(
    "data/splits/val.csv"
)

train_output = Path(
    "data/splits/train_small.csv"
)

val_output = Path(
    "data/splits/val_small.csv"
)


# ==========================================
# LOAD DATA
# ==========================================

print("Loading original splits...")

train_df = pd.read_csv(
    train_path
)

val_df = pd.read_csv(
    val_path
)


print(
    "Original training samples:",
    len(train_df)
)

print(
    "Original validation samples:",
    len(val_df)
)


# ==========================================
# CREATE SMALL TRAINING SET
# ==========================================

train_small = train_df.sample(
    n=min(TRAIN_SIZE, len(train_df)),
    random_state=RANDOM_STATE
)


# ==========================================
# CREATE SMALL VALIDATION SET
# ==========================================

val_small = val_df.sample(
    n=min(VAL_SIZE, len(val_df)),
    random_state=RANDOM_STATE
)


# ==========================================
# SAVE
# ==========================================

train_small.to_csv(
    train_output,
    index=False
)

val_small.to_csv(
    val_output,
    index=False
)


# ==========================================
# RESULTS
# ==========================================

print()
print("==========================================")
print("SMALL DATASET CREATED")
print("==========================================")

print(
    "Training samples:",
    len(train_small)
)

print(
    "Validation samples:",
    len(val_small)
)

print()
print(
    "Saved:",
    train_output
)

print(
    "Saved:",
    val_output
)
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset


class LULCDataset(Dataset):

    def __init__(self, csv_file):

        self.data = pd.read_csv(csv_file)

    def __len__(self):

        return len(self.data)

    def __getitem__(self, index):

        # -----------------------------------------
        # Get image and mask paths
        # -----------------------------------------

        image_path = self.data.iloc[index]["image"]
        mask_path = self.data.iloc[index]["mask"]

        # -----------------------------------------
        # Read satellite image
        # -----------------------------------------

        with rasterio.open(image_path) as src:
            image = src.read()

        # -----------------------------------------
        # Read mask
        # -----------------------------------------

        with rasterio.open(mask_path) as src:
            mask = src.read(1)

        # -----------------------------------------
        # Convert image to float
        # -----------------------------------------

        image = image.astype("float32")

        # -----------------------------------------
        # Normalize image
        #
        # Assuming the satellite data is stored
        # in the 0–255 range.
        # -----------------------------------------

        image = image / 255.0

        # -----------------------------------------
        # Convert NumPy → PyTorch
        # -----------------------------------------

        image = torch.from_numpy(image)

        mask = torch.from_numpy(
            mask.astype("int64")
        )

        return image, mask
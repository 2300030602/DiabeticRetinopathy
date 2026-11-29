from pathlib import Path

from PIL import Image

from src.data_pipeline.preprocessing import (
    train_transforms
)


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = (
    BASE_DIR /
    "data" /
    "aptos2019" /
    "raw"
)


# --------------------------------------------------
# Test image
# --------------------------------------------------

image_id = "000c1434d8d7"

image_path = (
    DATA_DIR /
    "train_images" /
    f"{image_id}.png"
)


# --------------------------------------------------
# Load image
# --------------------------------------------------

image = Image.open(
    image_path
).convert("RGB")


print("Original image size:")
print(image.size)


# --------------------------------------------------
# Apply preprocessing
# --------------------------------------------------

processed_image = train_transforms(
    image
)


# --------------------------------------------------
# Results
# --------------------------------------------------

print("\nProcessed image:")

print(
    "Shape:",
    processed_image.shape
)

print(
    "Data type:",
    processed_image.dtype
)
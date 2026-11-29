from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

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
    "aptos2019"
)

IMAGE_DIR = (
    DATA_DIR /
    "raw" /
    "train_images"
)

SPLIT_DIR = (
    DATA_DIR /
    "splits"
)

OUTPUT_DIR = (
    BASE_DIR /
    "preprocessed_images" /
    "samples"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# --------------------------------------------------
# Load training data
# --------------------------------------------------

train_df = pd.read_csv(
    SPLIT_DIR /
    "train.csv"
)


# --------------------------------------------------
# Select 4 random images
# --------------------------------------------------

sample_data = train_df.sample(
    n=4
)


# --------------------------------------------------
# Plot
# --------------------------------------------------

plt.figure(
    figsize=(12, 10)
)


for i, (_, row) in enumerate(
    sample_data.iterrows()
):

    image_id = str(
        row["id_code"]
    )

    image_path = (
        IMAGE_DIR /
        f"{image_id}.png"
    )

    # --------------------------------------------------
    # Load original image
    # --------------------------------------------------

    original = Image.open(
        image_path
    ).convert("RGB")


    # --------------------------------------------------
    # Apply complete preprocessing pipeline
    # --------------------------------------------------

    processed = train_transforms(
        original
    )


    # --------------------------------------------------
    # Convert tensor back to image
    # --------------------------------------------------

    processed = processed.permute(
        1, 2, 0
    ).numpy()


    # --------------------------------------------------
    # Display original
    # --------------------------------------------------

    plt.subplot(
        4,
        2,
        2 * i + 1
    )

    plt.imshow(
        original
    )

    plt.title(
        f"Before - {image_id}"
    )

    plt.axis("off")


    # --------------------------------------------------
    # Display final processed image
    # --------------------------------------------------

    plt.subplot(
        4,
        2,
        2 * i + 2
    )

    # Clip values because normalized images
    # can contain values outside 0-1
    processed_display = (
        processed - processed.min()
    ) / (
        processed.max() - processed.min()
    )

    plt.imshow(
        processed_display
    )

    plt.title(
        "After Preprocessing + Augmentation"
    )

    plt.axis("off")


# --------------------------------------------------
# Layout
# --------------------------------------------------

plt.suptitle(
    "Before and After Preprocessing",
    fontsize=16,
    fontweight="bold"
)

plt.tight_layout(
    rect=[0, 0, 1, 0.96]
)


# --------------------------------------------------
# Save result
# --------------------------------------------------

output_path = (
    OUTPUT_DIR /
    "preprocessing_results.png"
)

plt.savefig(
    output_path,
    dpi=150,
    bbox_inches="tight"
)

plt.show()


print(
    "\nPreprocessing visualization saved:"
)

print(
    output_path
)
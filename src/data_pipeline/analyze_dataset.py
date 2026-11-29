from pathlib import Path
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.model_selection import train_test_split


# --------------------------------------------------
# Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = BASE_DIR / "data" / "aptos2019"
RAW_DIR = DATA_DIR / "raw"

TRAIN_CSV = RAW_DIR / "train.csv"
TEST_CSV = RAW_DIR / "test.csv"

TRAIN_IMAGE_DIR = RAW_DIR / "train_images"
TEST_IMAGE_DIR = RAW_DIR / "test_images"

SPLIT_DIR = DATA_DIR / "splits"


# --------------------------------------------------
# Check dataset structure
# --------------------------------------------------

print("=" * 60)
print("DATASET STRUCTURE CHECK")
print("=" * 60)

print("Dataset folder exists:", DATA_DIR.exists())
print("Raw folder exists:", RAW_DIR.exists())
print("Train CSV exists:", TRAIN_CSV.exists())
print("Test CSV exists:", TEST_CSV.exists())
print("Train images folder exists:", TRAIN_IMAGE_DIR.exists())
print("Test images folder exists:", TEST_IMAGE_DIR.exists())


# --------------------------------------------------
# Load training CSV
# --------------------------------------------------

train_df = pd.read_csv(TRAIN_CSV)

print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("Column names:", train_df.columns.tolist())

print("\nFirst 5 rows:")
print(train_df.head())

print("\nNumber of labeled images:", len(train_df))

print("Classes:", sorted(train_df["diagnosis"].unique()))

print("Number of classes:", train_df["diagnosis"].nunique())


# --------------------------------------------------
# Class distribution
# --------------------------------------------------

class_counts = (
    train_df["diagnosis"]
    .value_counts()
    .sort_index()
)

class_percentages = (
    train_df["diagnosis"]
    .value_counts(normalize=True)
    .sort_index() * 100
)

print("\n" + "=" * 60)
print("CLASS DISTRIBUTION")
print("=" * 60)

print("\nImages per class:")
print(class_counts)

print("\nClass percentages:")
print(class_percentages.round(2))


# --------------------------------------------------
# Check first image
# --------------------------------------------------

first_id = train_df.iloc[0]["id_code"]

first_image_path = TRAIN_IMAGE_DIR / f"{first_id}.png"

print("\n" + "=" * 60)
print("IMAGE INFORMATION")
print("=" * 60)

print("First image ID:", first_id)
print("Image path:", first_image_path)
print("Image exists:", first_image_path.exists())

if first_image_path.exists():

    with Image.open(first_image_path) as img:
        print("Image size:", img.size)
        print("Image mode:", img.mode)


# --------------------------------------------------
# Check image dimensions
# --------------------------------------------------

image_sizes = []

for image_id in train_df["id_code"]:

    image_path = TRAIN_IMAGE_DIR / f"{image_id}.png"

    if image_path.exists():

        try:
            with Image.open(image_path) as img:
                image_sizes.append(img.size)

        except Exception:
            pass


size_counts = Counter(image_sizes)

print("\nNumber of unique image dimensions:", len(size_counts))

print("\nMost common image dimensions:")

for size, count in size_counts.most_common(10):
    print(size, ":", count)


# --------------------------------------------------
# Check image modes
# --------------------------------------------------

image_modes = []

for image_id in train_df["id_code"]:

    image_path = TRAIN_IMAGE_DIR / f"{image_id}.png"

    if image_path.exists():

        try:
            with Image.open(image_path) as img:
                image_modes.append(img.mode)

        except Exception:
            pass


mode_counts = Counter(image_modes)

print("\nImage modes:")

for mode, count in mode_counts.items():
    print(mode, ":", count)


# --------------------------------------------------
# Check missing images
# --------------------------------------------------

missing_images = []

for image_id in train_df["id_code"]:

    image_path = TRAIN_IMAGE_DIR / f"{image_id}.png"

    if not image_path.exists():
        missing_images.append(image_id)


print("\nNumber of missing images:", len(missing_images))

if missing_images:
    print("First missing image IDs:")
    print(missing_images[:20])


# --------------------------------------------------
# Check corrupted images
# --------------------------------------------------

corrupted_images = []

for image_id in train_df["id_code"]:

    image_path = TRAIN_IMAGE_DIR / f"{image_id}.png"

    if image_path.exists():

        try:

            with Image.open(image_path) as img:
                img.verify()

        except Exception:
            corrupted_images.append(image_id)


print("\nNumber of corrupted images:", len(corrupted_images))

if corrupted_images:
    print("First corrupted image IDs:")
    print(corrupted_images[:20])


# --------------------------------------------------
# Check conflicting labels
# --------------------------------------------------

label_counts = (
    train_df
    .groupby("id_code")["diagnosis"]
    .nunique()
)

conflicting_labels = label_counts[label_counts > 1]

print("\nImages with conflicting labels:", len(conflicting_labels))


# --------------------------------------------------
# Create Train / Validation / Test split
# --------------------------------------------------

train_data, temp_data = train_test_split(
    train_df,
    test_size=0.30,
    stratify=train_df["diagnosis"],
    random_state=42
)

val_data, test_data = train_test_split(
    temp_data,
    test_size=0.50,
    stratify=temp_data["diagnosis"],
    random_state=42
)


print("\n" + "=" * 60)
print("DATASET SPLIT")
print("=" * 60)

print("Train:", len(train_data))
print("Validation:", len(val_data))
print("Test:", len(test_data))


# --------------------------------------------------
# Verify class distribution
# --------------------------------------------------

print("\nTRAIN CLASS DISTRIBUTION")

print(
    train_data["diagnosis"]
    .value_counts(normalize=True)
    .sort_index()
    .round(3)
)

print("\nVALIDATION CLASS DISTRIBUTION")

print(
    val_data["diagnosis"]
    .value_counts(normalize=True)
    .sort_index()
    .round(3)
)

print("\nTEST CLASS DISTRIBUTION")

print(
    test_data["diagnosis"]
    .value_counts(normalize=True)
    .sort_index()
    .round(3)
)


# --------------------------------------------------
# Save splits
# --------------------------------------------------

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

train_data.to_csv(
    SPLIT_DIR / "train.csv",
    index=False
)

val_data.to_csv(
    SPLIT_DIR / "validation.csv",
    index=False
)

test_data.to_csv(
    SPLIT_DIR / "test.csv",
    index=False
)

print("\nSplits saved successfully.")

print("Train split:", SPLIT_DIR / "train.csv")
print("Validation split:", SPLIT_DIR / "validation.csv")
print("Test split:", SPLIT_DIR / "test.csv")


# --------------------------------------------------
# Display sample images
# --------------------------------------------------

class_names = {
    0: "No DR",
    1: "Mild",
    2: "Moderate",
    3: "Severe",
    4: "Proliferative DR"
}

sample_data = train_df.sample(n=12)

plt.figure(figsize=(12, 9))

for i, (_, row) in enumerate(sample_data.iterrows()):

    image_id = row["id_code"]
    diagnosis = row["diagnosis"]

    image_path = TRAIN_IMAGE_DIR / f"{image_id}.png"

    if not image_path.exists():
        continue

    img = Image.open(image_path).convert("RGB")

    plt.subplot(3, 4, i + 1)

    plt.imshow(img)

    plt.title(
        f"Class {diagnosis}: {class_names[diagnosis]}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()


print("\n" + "=" * 60)
print("DATASET ANALYSIS COMPLETED")
print("=" * 60)
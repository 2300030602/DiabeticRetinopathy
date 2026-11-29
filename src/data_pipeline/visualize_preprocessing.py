import random
import sys
from pathlib import Path

# Auto-detect project root whether run from root or src/data_pipeline/
CURRENT_FILE = Path(__file__).resolve()
PROJECT_ROOT = (
    CURRENT_FILE.parents[2]
    if CURRENT_FILE.parent.name == "data_pipeline"
    else CURRENT_FILE.parent
)
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torchvision.transforms.functional as TF

# --- Local PyCharm Paths ---
DATA_ROOT = PROJECT_ROOT / "data" / "aptos2019"
RAW_DIR = DATA_ROOT / "raw" / "train_images"
SPLIT_CSV = DATA_ROOT / "splits" / "train.csv"
RGB_DIR = DATA_ROOT / "preprocessed_rgb"
GLPCSI_DIR = DATA_ROOT / "preprocessed_glpcsi"

OUTPUT_DIR = PROJECT_ROOT / "results" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 456
GRADE_LABELS = {
    0: "Grade 0 (No DR)",
    1: "Grade 1 (Mild)",
    2: "Grade 2 (Moderate)",
    3: "Grade 3 (Severe)",
    4: "Grade 4 (Proliferative)",
}


def crop_retina_square(img_bgr: np.ndarray, margin: int = 5) -> np.ndarray:
    h_orig, w_orig = img_bgr.shape[:2]
    scale = 512.0 / max(h_orig, w_orig)
    small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return img_bgr

    x_s, y_s, w_s, h_s = cv2.boundingRect(max(contours, key=cv2.contourArea))
    x, y, w, h = int(x_s / scale), int(y_s / scale), int(w_s / scale), int(h_s / scale)

    cx, cy = x + w // 2, y + h // 2
    radius = (max(w, h) // 2) + margin
    x_min, x_max = cx - radius, cx + radius
    y_min, y_max = cy - radius, cy + radius

    pad_left, pad_top = max(0, -x_min), max(0, -y_min)
    pad_right, pad_bottom = max(0, x_max - w_orig), max(0, y_max - h_orig)

    if any([pad_left, pad_top, pad_right, pad_bottom]):
        img_bgr = cv2.copyMakeBorder(
            img_bgr, pad_top, pad_bottom, pad_left, pad_right,
            borderType=cv2.BORDER_CONSTANT, value=[0, 0, 0]
        )
        x_min += pad_left
        x_max += pad_left
        y_min += pad_top
        y_max += pad_top

    cropped = img_bgr[y_min:y_max, x_min:x_max]
    return cropped if cropped.size > 0 else img_bgr


def make_glpcsi_pil(raw_path: Path) -> Image.Image:
    img_bgr = cv2.imread(str(raw_path))
    cropped = crop_retina_square(img_bgr, margin=5)
    _, green, _ = cv2.split(cropped)

    lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
    lightness, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(lightness)

    green_stretched = cv2.normalize(green, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closing = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    black_tophat = cv2.subtract(closing, green)
    lesion_channel = cv2.normalize(black_tophat, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    composite = np.dstack([l_enhanced, green_stretched, lesion_channel])
    resized = cv2.resize(composite, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return Image.fromarray(resized)


def make_rgb_pil(raw_path: Path) -> Image.Image:
    img_bgr = cv2.imread(str(raw_path))
    cropped = crop_retina_square(img_bgr, margin=5)
    resized = cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB))


def apply_random_augmentation(img: Image.Image) -> tuple[Image.Image, str]:
    """Applies a guaranteed visible flip and/or orthogonal rotation and returns its label."""
    ops = []
    h_flip = random.choice([True, False])
    v_flip = random.choice([True, False])
    angle = random.choice([90, 180, 270] if not (h_flip or v_flip) else [0, 90, 180, 270])

    if h_flip:
        img = TF.hflip(img)
        ops.append("H-Flip")
    if v_flip:
        img = TF.vflip(img)
        ops.append("V-Flip")
    if angle != 0:
        img = TF.rotate(img, angle=angle)
        ops.append(f"Rot {angle}°")

    return img, " + ".join(ops)


def main():
    df = pd.read_csv(SPLIT_CSV)

    # Pick 1 fresh random image per grade (0, 1, 2, 3, 4) every run
    samples = [
        df[df["diagnosis"] == g].sample(1).iloc[0]
        for g in [0, 1, 2, 3, 4]
    ]

    # ==========================================================================
    # FIGURE 1: 5x3 Grid (Raw | Baseline RGB + Aug | GLPCSI Composite + Aug)
    # ==========================================================================
    fig, axes = plt.subplots(5, 3, figsize=(12, 19))
    col_titles = [
        "1. Raw Fundus Image",
        "2. Baseline RGB + Aug (456×456)",
        "3. GLPCSI Composite + Aug (456×456)",
    ]

    for row_idx, row in enumerate(samples):
        img_id = str(row["id_code"])
        grade_name = GRADE_LABELS[int(row["diagnosis"])]
        raw_path = RAW_DIR / f"{img_id}.png"

        raw_img = Image.open(raw_path).convert("RGB")
        rgb_img = (
            Image.open(RGB_DIR / f"{img_id}.png").convert("RGB")
            if (RGB_DIR / f"{img_id}.png").exists()
            else make_rgb_pil(raw_path)
        )
        glpcsi_img = (
            Image.open(GLPCSI_DIR / f"{img_id}.png").convert("RGB")
            if (GLPCSI_DIR / f"{img_id}.png").exists()
            else make_glpcsi_pil(raw_path)
        )

        # Apply random training augmentations directly to Baseline RGB and GLPCSI
        aug_rgb, rgb_aug_desc = apply_random_augmentation(rgb_img)
        aug_glpcsi, glpcsi_aug_desc = apply_random_augmentation(glpcsi_img)

        row_imgs = [raw_img, aug_rgb, aug_glpcsi]
        row_captions = ["Original", rgb_aug_desc, glpcsi_aug_desc]

        for col_idx, (img, cap) in enumerate(zip(row_imgs, row_captions)):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.axis("off")

            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11, fontweight="bold", pad=12)

            if col_idx in (1, 2):
                ax.text(
                    0.5, -0.05, cap,
                    transform=ax.transAxes,
                    fontsize=9, fontweight="bold", color="#1f77b4",
                    ha="center", va="top"
                )

            if col_idx == 0:
                ax.text(
                    -0.08, 0.5, f"{grade_name}\n({img_id})",
                    transform=ax.transAxes,
                    fontsize=9.5, fontweight="bold", va="center", ha="right", rotation=90
                )

    fig.suptitle(
        "Retinal Preprocessing & Training Augmentation (Grades 0–4)",
        fontsize=15, fontweight="bold", y=0.975
    )
    plt.tight_layout(rect=[0.04, 0.02, 1.0, 0.945], h_pad=2.4, w_pad=1.4)
    comp_path = OUTPUT_DIR / "preprocessing_comparison.png"
    plt.savefig(comp_path, dpi=200, bbox_inches="tight")
    plt.show()

    # ==========================================================================
    # FIGURE 2: 1x3 Grid of Individual GLPCSI Channels (Random Grade 3 or 4)
    # ==========================================================================
    severe_sample = random.choice([samples[3], samples[4]])
    sample_id = str(severe_sample["id_code"])
    sample_grade = GRADE_LABELS[int(severe_sample["diagnosis"])]

    glpcsi_path = GLPCSI_DIR / f"{sample_id}.png"
    glpcsi_sample = (
        Image.open(glpcsi_path).convert("RGB")
        if glpcsi_path.exists()
        else make_glpcsi_pil(RAW_DIR / f"{sample_id}.png")
    )
    ch1, ch2, ch3 = glpcsi_sample.split()

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    channel_info = [
        (ch1, "Channel 1: CLAHE Lightness\n(Illumination & Structure)", "gray"),
        (ch2, "Channel 2: Stretched Green\n(High-Contrast Blood Vessels)", "Greens"),
        (ch3, "Channel 3: Black Top-Hat\n(Dark Microaneurysms & Lesions)", "inferno"),
    ]
    for idx, (ch, title, cmap) in enumerate(channel_info):
        axes[idx].imshow(ch, cmap=cmap)
        axes[idx].set_title(title, fontsize=10.5, fontweight="bold", pad=10)
        axes[idx].axis("off")

    fig.suptitle(
        f"GLPCSI Feature Channel Decomposition — {sample_grade} ({sample_id})",
        fontsize=13.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.88], w_pad=1.5)
    ch_path = OUTPUT_DIR / "glpcsi_channels.png"
    plt.savefig(ch_path, dpi=200, bbox_inches="tight")
    plt.show()

    print(f"Saved plots to:\n- {comp_path}\n- {ch_path}")


if __name__ == "__main__":
    main()
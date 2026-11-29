# preprocessing for standard rgb
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path("/kaggle/working/DiabeticRetinopathy")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import pandas as pd
from tqdm import tqdm
from src.utils.config import get_environment_paths

PATHS = get_environment_paths()
RAW_IMAGE_DIR = PATHS["RAW_IMAGE_DIR"]
SPLIT_DIR = PATHS["SPLIT_DIR"]
OUTPUT_DIR = PATHS["PREPROCESSED_DIR"]
IMAGE_SIZE = 456

def crop_retina_square(img_bgr, margin=5):
    try:
        h_orig, w_orig = img_bgr.shape[:2]
        scale = 512.0 / max(h_orig, w_orig)
        small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img_bgr

        largest_contour = max(contours, key=cv2.contourArea)
        x_s, y_s, w_s, h_s = cv2.boundingRect(largest_contour)

        x = int(x_s / scale)
        y = int(y_s / scale)
        w = int(w_s / scale)
        h = int(h_s / scale)

        cx, cy = x + w // 2, y + h // 2
        radius = (max(w, h) // 2) + margin

        x_min, x_max = cx - radius, cx + radius
        y_min, y_max = cy - radius, cy + radius

        pad_left = max(0, -x_min)
        pad_top = max(0, -y_min)
        pad_right = max(0, x_max - w_orig)
        pad_bottom = max(0, y_max - h_orig)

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
    except Exception:
        min_dim = min(img_bgr.shape[:2])
        cy, cx = img_bgr.shape[0] // 2, img_bgr.shape[1] // 2
        r = min_dim // 2
        return img_bgr[cy - r:cy + r, cx - r:cx + r]

def run_offline_preprocessing_baseline():
    all_ids = set()
    for split in ["train.csv", "validation.csv", "test.csv"]:
        csv_path = SPLIT_DIR / split
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            all_ids.update(df["id_code"].astype(str).tolist())

    existing_files = {p.stem for p in OUTPUT_DIR.glob("*.png")}
    remaining_ids = [img_id for img_id in all_ids if img_id not in existing_files]

    print(f"Total Unique Images Target : {len(all_ids)}")
    print(f"Already Preprocessed       : {len(existing_files)}")
    print(f"Remaining to Process       : {len(remaining_ids)}")

    for image_id in tqdm(remaining_ids, desc="Preprocessing Standard RGB Images"):
        save_path = OUTPUT_DIR / f"{image_id}.png"
        raw_path = RAW_IMAGE_DIR / f"{image_id}.png"

        if not raw_path.exists():
            continue

        try:
            img_bgr = cv2.imread(str(raw_path))
            if img_bgr is None:
                continue

            cropped = crop_retina_square(img_bgr, margin=5)
            resized = cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
            cv2.imwrite(str(save_path), resized)
        except Exception as e:
            continue

    total_done = len(list(OUTPUT_DIR.glob("*.png")))
    print(f"\nCompleted! Total baseline images: {total_done}/{len(all_ids)}")

run_offline_preprocessing_baseline()
# and pre-processing for glpcsi
# %%writefile /kaggle/working/DiabeticRetinopathy/src/data_pipeline/offline_preprocess.py
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm
from src.utils.config import get_environment_paths

PATHS = get_environment_paths()
RAW_IMAGE_DIR = PATHS["RAW_IMAGE_DIR"]
SPLIT_DIR = PATHS["SPLIT_DIR"]
OUTPUT_DIR = PATHS["PREPROCESSED_DIR"]

IMAGE_SIZE = 456


def crop_retina_square(img_bgr, margin=5):
    """Safely crops the retinal disc; falls back to center-square crop on error."""
    try:
        # Downscale for faster, stable contour finding if image is huge
        h_orig, w_orig = img_bgr.shape[:2]
        scale = 512.0 / max(h_orig, w_orig)
        small = cv2.resize(img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img_bgr

        largest_contour = max(contours, key=cv2.contourArea)
        x_s, y_s, w_s, h_s = cv2.boundingRect(largest_contour)

        # Scale coordinates back up to original image
        x = int(x_s / scale)
        y = int(y_s / scale)
        w = int(w_s / scale)
        h = int(h_s / scale)

        cx, cy = x + w // 2, y + h // 2
        radius = (max(w, h) // 2) + margin

        x_min, x_max = cx - radius, cx + radius
        y_min, y_max = cy - radius, cy + radius

        pad_left = max(0, -x_min)
        pad_top = max(0, -y_min)
        pad_right = max(0, x_max - w_orig)
        pad_bottom = max(0, y_max - h_orig)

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
    except Exception:
        # Fallback: square crop around image center
        min_dim = min(img_bgr.shape[:2])
        cy, cx = img_bgr.shape[0] // 2, img_bgr.shape[1] // 2
        r = min_dim // 2
        return img_bgr[cy - r:cy + r, cx - r:cx + r]


def process_glpcsi(img_bgr):
    cropped = crop_retina_square(img_bgr, margin=5)
    _, green, _ = cv2.split(cropped)

    # 1. CLAHE lightness enhancement
    lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
    lightness, _, _ = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(lightness)

    # 2. Contrast-stretched green channel
    green_stretched = cv2.normalize(green, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    # 3. Morphological black top-hat lesion channel
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    closing = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
    black_tophat = cv2.subtract(closing, green)
    lesion_channel = cv2.normalize(black_tophat, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)

    composite = np.dstack([l_enhanced, green_stretched, lesion_channel])
    resized = cv2.resize(composite, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)
    return resized


def run_offline_preprocessing():
    all_ids = set()
    for split in ["train.csv", "validation.csv", "test.csv"]:
        csv_path = SPLIT_DIR / split
        if csv_path.exists():
            df = pd.read_csv(csv_path)
            all_ids.update(df["id_code"].astype(str).tolist())

    print(f"Total Unique Images Target: {len(all_ids)}")

    # Check how many are already finished
    existing_files = {p.stem for p in OUTPUT_DIR.glob("*.png")}
    print(f"Already Processed        : {len(existing_files)}")
    remaining_ids = [img_id for img_id in all_ids if img_id not in existing_files]
    print(f"Remaining to Process     : {len(remaining_ids)}")

    for image_id in tqdm(remaining_ids, desc="Resuming Preprocessing"):
        save_path = OUTPUT_DIR / f"{image_id}.png"
        raw_path = RAW_IMAGE_DIR / f"{image_id}.png"

        if not raw_path.exists():
            continue

        try:
            img_bgr = cv2.imread(str(raw_path))
            if img_bgr is None:
                continue

            processed = process_glpcsi(img_bgr)
            cv2.imwrite(str(save_path), processed)
        except Exception as e:
            print(f"\nWarning: Skipped error on image {image_id}: {e}")
            continue

    total_done = len(list(OUTPUT_DIR.glob("*.png")))
    print(f"\nCompleted! Total preprocessed images in directory: {total_done}/{len(all_ids)}")


if __name__ == "__main__":
    run_offline_preprocessing()
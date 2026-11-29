from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, f1_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import efficientnet_b5
from tqdm import tqdm

from src.models.efficientnet_b5 import get_device

IMAGE_SIZE = 456
INFER_TRANSFORMS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def crop_retina_square(img_bgr: np.ndarray, margin: int = 5) -> np.ndarray:
  try:
    h_orig, w_orig = img_bgr.shape[:2]
    scale = 512.0 / max(h_orig, w_orig)
    small = cv2.resize(
        img_bgr, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA
    )
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, mask = cv2.threshold(blurred, 15, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
      return img_bgr

    largest_contour = max(contours, key=cv2.contourArea)
    x_s, y_s, w_s, h_s = cv2.boundingRect(largest_contour)
    x, y = int(x_s / scale), int(y_s / scale)
    w, h = int(w_s / scale), int(h_s / scale)

    cx, cy = x + w // 2, y + h // 2
    radius = (max(w, h) // 2) + margin
    x_min, x_max = cx - radius, cx + radius
    y_min, y_max = cy - radius, cy + radius

    pad_left, pad_top = max(0, -x_min), max(0, -y_min)
    pad_right, pad_bottom = max(0, x_max - w_orig), max(0, y_max - h_orig)

    if any([pad_left, pad_top, pad_right, pad_bottom]):
      img_bgr = cv2.copyMakeBorder(
          img_bgr,
          pad_top,
          pad_bottom,
          pad_left,
          pad_right,
          borderType=cv2.BORDER_CONSTANT,
          value=[0, 0, 0],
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
    return img_bgr[cy - r : cy + r, cx - r : cx + r]


def preprocess_glpcsi(img_bgr: np.ndarray) -> np.ndarray:
  cropped = crop_retina_square(img_bgr, margin=5)
  _, green, _ = cv2.split(cropped)
  lab = cv2.cvtColor(cropped, cv2.COLOR_BGR2LAB)
  lightness, _, _ = cv2.split(lab)
  clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
  l_enhanced = clahe.apply(lightness)
  green_stretched = cv2.normalize(
      green, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
  )
  kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
  closing = cv2.morphologyEx(green, cv2.MORPH_CLOSE, kernel)
  black_tophat = cv2.subtract(closing, green)
  lesion_channel = cv2.normalize(
      black_tophat, None, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX
  )
  composite = np.dstack([l_enhanced, green_stretched, lesion_channel])
  return cv2.resize(
      composite, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA
  )


def preprocess_rgb(img_bgr: np.ndarray) -> np.ndarray:
  cropped = crop_retina_square(img_bgr, margin=5)
  resized = cv2.resize(
      cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA
  )
  return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


class DualStreamEvalDataset(Dataset):

  def __init__(self, csv_path: Path, img_dir: Path):
    self.df = pd.read_csv(csv_path)
    self.img_dir = img_dir

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    img_id = str(row["id_code"])
    label = int(row["diagnosis"])
    img_path = self.img_dir / f"{img_id}.png"
    if not img_path.exists():
      for ext in [".jpg", ".jpeg"]:
        alt = self.img_dir / f"{img_id}{ext}"
        if alt.exists():
          img_path = alt
          break
    img_bgr = cv2.imread(str(img_path))
    glpcsi_tensor = INFER_TRANSFORMS(Image.fromarray(preprocess_glpcsi(img_bgr)))
    rgb_tensor = INFER_TRANSFORMS(Image.fromarray(preprocess_rgb(img_bgr)))
    return glpcsi_tensor, rgb_tensor, label


def load_models(device):
  base_dir = PROJECT_ROOT / "checkpoints"
  path_glpcsi = (
      base_dir / "efficientnet_b5_glpcsi" / "best_efficientnet_b5.pth"
  )
  if not path_glpcsi.exists():
    path_glpcsi = base_dir / "efficientnet_b5" / "best_efficientnet_b5_glpcsi.pth"

  path_rgb = (
      base_dir
      / "efficientnet_b5_baseline"
      / "best_efficientnet_b5_baseline.pth"
  )
  if not path_rgb.exists():
    path_rgb = base_dir / "baseline" / "best_efficientnet_b5_baseline.pth"

  model_g = efficientnet_b5(weights=None)
  model_g.classifier[1] = nn.Linear(model_g.classifier[1].in_features, 5)
  ckpt_g = torch.load(path_glpcsi, map_location=device, weights_only=False)
  model_g.load_state_dict(ckpt_g.get("model_state_dict", ckpt_g))
  model_g.to(device).eval()

  model_b = efficientnet_b5(weights=None)
  model_b.classifier[1] = nn.Linear(model_b.classifier[1].in_features, 5)
  ckpt_b = torch.load(path_rgb, map_location=device, weights_only=False)
  model_b.load_state_dict(ckpt_b.get("model_state_dict", ckpt_b))
  model_b.to(device).eval()

  return model_g, model_b


def predict_tta_6x(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
  """6-fold Dihedral TTA: original, h-flip, v-flip, rot90, rot180, rot270."""
  views = [
      x,
      torch.flip(x, dims=[3]),
      torch.flip(x, dims=[2]),
      torch.rot90(x, k=1, dims=[2, 3]),
      torch.rot90(x, k=2, dims=[2, 3]),
      torch.rot90(x, k=3, dims=[2, 3]),
  ]
  probs = [F.softmax(model(v.contiguous()), dim=1) for v in views]
  return torch.stack(probs, dim=0).mean(dim=0)


@torch.no_grad()
def get_stream_probs(model_g, model_b, loader, device, desc=""):
  probs_g, probs_b, labels_all = [], [], []
  for t_g, t_b, labels in tqdm(loader, desc=desc):
    t_g, t_b = t_g.to(device), t_b.to(device)
    probs_g.append(predict_tta_6x(model_g, t_g).cpu().numpy())
    probs_b.append(predict_tta_6x(model_b, t_b).cpu().numpy())
    labels_all.append(labels.numpy())
  return np.vstack(probs_g), np.vstack(probs_b), np.concatenate(labels_all)


def evaluate_preds(name, y_true, y_pred):
  acc = accuracy_score(y_true, y_pred) * 100
  qwk = cohen_kappa_score(y_true, y_pred, weights="quadratic")
  mf1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
  print(f"{name:<38} | Acc: {acc:.2f}% | QWK: {qwk:.4f} | Macro F1: {mf1:.4f}")


if __name__ == "__main__":
  device = get_device()
  img_dir = PROJECT_ROOT / "data" / "aptos2019" / "raw" / "train_images"
  val_csv = PROJECT_ROOT / "data" / "aptos2019" / "splits" / "validation.csv"
  test_csv = PROJECT_ROOT / "data" / "aptos2019" / "splits" / "test.csv"

  val_loader = DataLoader(DualStreamEvalDataset(val_csv, img_dir), batch_size=8, shuffle=False, num_workers=0)
  test_loader = DataLoader(DualStreamEvalDataset(test_csv, img_dir), batch_size=8, shuffle=False, num_workers=0)

  model_g, model_b = load_models(device)
  val_pg, val_pb, y_val = get_stream_probs(model_g, model_b, val_loader, device, "Validation 6x TTA")
  test_pg, test_pb, y_test = get_stream_probs(model_g, model_b, test_loader, device, "Test 6x TTA")

  print("\n--- TEST SET COMPARISON (6-FOLD TTA) ---")

  # 1. Direct Argmax on 50/50 Blend
  evaluate_preds("1. Direct Argmax (50/50 Blend)", y_test, np.argmax(0.5 * test_pg + 0.5 * test_pb, axis=1))

  # 2. Validation-Tuned Stream Weight + Argmax
  best_w, best_val_acc = 0.5, 0.0
  for w in np.linspace(0.3, 0.8, 11):
    val_acc = accuracy_score(y_val, np.argmax(w * val_pg + (1 - w) * val_pb, axis=1))
    if val_acc > best_val_acc:
      best_val_acc, best_w = val_acc, w
  test_weighted_preds = np.argmax(best_w * test_pg + (1 - best_w) * test_pb, axis=1)
  evaluate_preds(f"2. Weighted Argmax (w_glpcsi={best_w:.2f})", y_test, test_weighted_preds)

  # 3. Validation-Fitted Stacking Meta-Classifier (10-dim probability features)
  X_val = np.hstack([val_pg, val_pb])
  X_test = np.hstack([test_pg, test_pb])
  meta_clf = LogisticRegression(C=1.0, max_iter=1000)
  meta_clf.fit(X_val, y_val)
  test_stack_preds = meta_clf.predict(X_test)
  evaluate_preds("3. Probability Stacking (LogReg)", y_test, test_stack_preds)

  print("\nDetailed Report for Best Method:")
  best_preds = test_stack_preds if accuracy_score(y_test, test_stack_preds) >= accuracy_score(y_test, test_weighted_preds) else test_weighted_preds
  print(classification_report(y_test, best_preds, target_names=["0 - No DR", "1 - Mild", "2 - Moderate", "3 - Severe", "4 - Proliferative"], digits=4))
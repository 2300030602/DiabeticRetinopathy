from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import classification_report, cohen_kappa_score, confusion_matrix
from src.data_pipeline.preprocessing import val_transforms
from src.models.efficientnet_b5 import create_efficientnet_b5, get_device
from src.training.loss_and_optimizer import OptimizedRounder
from src.utils.config import get_environment_paths
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from PIL import Image

CLASS_NAMES = [
    "0 - No DR",
    "1 - Mild",
    "2 - Moderate",
    "3 - Severe",
    "4 - Proliferative",
]


class DualTestDataset(Dataset):

  def __init__(self, csv_file, glpcsi_dir, rgb_dir, transform=None):
    self.df = pd.read_csv(csv_file)
    self.glpcsi_dir = Path(glpcsi_dir)
    self.rgb_dir = Path(rgb_dir)
    self.transform = transform

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    image_id = f"{row['id_code']}.png"
    img_glpcsi = Image.open(self.glpcsi_dir / image_id).convert("RGB")
    img_rgb = Image.open(self.rgb_dir / image_id).convert("RGB")
    if self.transform:
      img_glpcsi = self.transform(img_glpcsi)
      img_rgb = self.transform(img_rgb)
    return (
        img_glpcsi,
        img_rgb,
        torch.tensor(int(row["diagnosis"]), dtype=torch.long),
    )


def predict_tta(model, imgs):
  p1 = F.softmax(model(imgs), dim=1)
  p2 = F.softmax(model(torch.flip(imgs, dims=[3]).contiguous()), dim=1)
  p3 = F.softmax(model(torch.flip(imgs, dims=[2]).contiguous()), dim=1)
  return (p1 + p2 + p3) / 3.0


def main():
  paths = get_environment_paths()
  project_dir = paths["PROJECT_DIR"]

  split_csv = paths["SPLIT_DIR"] / "test.csv"
  glpcsi_dir = paths["GLPCSI_DIR"]
  rgb_dir = paths["RGB_DIR"]

  ckpt_glpcsi = (
      project_dir
      / "checkpoints"
      / "efficientnet_b5_glpcsi"
      / "best_efficientnet_b5.pth"
  )
  if not ckpt_glpcsi.exists():
    ckpt_glpcsi = (
        project_dir
        / "checkpoints"
        / "efficientnet_b5"
        / "best_efficientnet_b5_glpcsi.pth"
    )

  ckpt_baseline = (
      project_dir
      / "checkpoints"
      / "efficientnet_b5_baseline"
      / "best_efficientnet_b5_baseline.pth"
  )
  if not ckpt_baseline.exists():
    ckpt_baseline = (
        project_dir
        / "checkpoints"
        / "baseline"
        / "best_efficientnet_b5_baseline.pth"
    )

  output_dir = project_dir / "results" / "ensemble_improved"
  output_dir.mkdir(parents=True, exist_ok=True)

  device = get_device()
  print(f"Evaluating Ensemble on: {device}")

  ckpt_g = torch.load(ckpt_glpcsi, map_location=device, weights_only=False)
  model_g = create_efficientnet_b5(pretrained=False).to(device)
  model_g.load_state_dict(
      ckpt_g["model_state_dict"] if "model_state_dict" in ckpt_g else ckpt_g
  )
  model_g.eval()

  ckpt_b = torch.load(ckpt_baseline, map_location=device, weights_only=False)
  model_b = create_efficientnet_b5(pretrained=False).to(device)
  model_b.load_state_dict(
      ckpt_b["model_state_dict"] if "model_state_dict" in ckpt_b else ckpt_b
  )
  model_b.eval()

  test_dataset = DualTestDataset(
      split_csv, glpcsi_dir, rgb_dir, transform=val_transforms
  )
  test_loader = DataLoader(
      test_dataset, batch_size=8, shuffle=False, num_workers=0
  )

  all_targets, ensemble_exp = [], []

  with torch.no_grad():
    for img_g, img_b, labels in tqdm(
        test_loader, desc="Running TTA Inference"
    ):
      img_g, img_b = img_g.to(device), img_b.to(device)
      prob_g = predict_tta(model_g, img_g)
      prob_b = predict_tta(model_b, img_b)

      prob_avg = (prob_g + prob_b) / 2.0
      exp_score = torch.sum(prob_avg * torch.arange(5).to(device), dim=1)

      ensemble_exp.extend(exp_score.cpu().numpy())
      all_targets.extend(labels.numpy())

  all_targets = np.array(all_targets)
  ensemble_exp = np.array(ensemble_exp)

  raw_thresholds = ckpt_g.get("thresholds", [0.5, 1.5, 2.5, 3.5])
  thresholds = [float(t) for t in raw_thresholds]

  rounder = OptimizedRounder()
  rounder.coef_ = thresholds
  ensemble_preds = rounder.predict(ensemble_exp)

  acc = (ensemble_preds == all_targets).mean() * 100
  qwk = cohen_kappa_score(all_targets, ensemble_preds, weights="quadratic")

  print("\n" + "=" * 65)
  print("FINAL UPGRADED ENSEMBLE METRICS")
  print(f"Test Accuracy : {acc:.2f}%")
  print(f"Test QWK      : {qwk:.4f}")
  print("=" * 65)

  report = classification_report(
      all_targets, ensemble_preds, target_names=CLASS_NAMES, digits=4
  )
  print(report)

  with open(output_dir / "ensemble_classification_report.txt", "w") as f:
    f.write(f"Acc: {acc:.2f}%\nQWK: {qwk:.4f}\n\n" + report)

  cm = confusion_matrix(all_targets, ensemble_preds)
  cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

  plt.figure(figsize=(9, 7))
  sns.heatmap(
      cm_norm,
      annot=True,
      fmt=".2f",
      cmap="Blues",
      xticklabels=CLASS_NAMES,
      yticklabels=CLASS_NAMES,
  )
  plt.title(
      f"Upgraded Ensemble Confusion Matrix (Test QWK: {qwk:.4f})", fontsize=13
  )
  plt.xlabel("Predicted Grade")
  plt.ylabel("Ground Truth Grade")
  plt.tight_layout()
  plt.savefig(output_dir / "upgraded_ensemble_cm.png", dpi=200)
  plt.close()

  print(f"✓ All outputs successfully saved to: {output_dir}")


if __name__ == "__main__":
  main()
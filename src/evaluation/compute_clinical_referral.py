from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from src.data_pipeline.preprocessing import val_transforms
from src.models.efficientnet_b5 import create_efficientnet_b5, get_device
from src.training.loss_and_optimizer import OptimizedRounder
from src.utils.config import get_environment_paths
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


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
    return img_glpcsi, img_rgb, int(row["diagnosis"])


def predict_tta(model, imgs):
  p1 = F.softmax(model(imgs), dim=1)
  p2 = F.softmax(model(torch.flip(imgs, dims=[3]).contiguous()), dim=1)
  p3 = F.softmax(model(torch.flip(imgs, dims=[2]).contiguous()), dim=1)
  return (p1 + p2 + p3) / 3.0


def calculate_clinical_metrics(y_true_bin, preds_bin, probs_referable):
  tn, fp, fn, tp = confusion_matrix(y_true_bin, preds_bin).ravel()
  sensitivity = (tp / (tp + fn)) * 100 if (tp + fn) > 0 else 0.0
  specificity = (tn / (tn + fp)) * 100 if (tn + fp) > 0 else 0.0
  ppv = (tp / (tp + fp)) * 100 if (tp + fp) > 0 else 0.0
  npv = (tn / (tn + fn)) * 100 if (tn + fn) > 0 else 0.0
  accuracy = ((tp + tn) / (tp + tn + fp + fn)) * 100
  auc = roc_auc_score(y_true_bin, probs_referable)

  return {
      "Sensitivity": sensitivity,
      "Specificity": specificity,
      "PPV": ppv,
      "NPV": npv,
      "Accuracy": accuracy,
      "AUC": auc,
  }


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
  print(f"Running Clinical Referral Evaluation on: {device}")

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

  probs_g_list, probs_b_list, true_labels = [], [], []

  with torch.no_grad():
    for img_g, img_b, labels in tqdm(test_loader, desc="Inference"):
      img_g, img_b = img_g.to(device), img_b.to(device)
      p_g = predict_tta(model_g, img_g).cpu().numpy()
      p_b = predict_tta(model_b, img_b).cpu().numpy()

      probs_g_list.extend(p_g)
      probs_b_list.extend(p_b)
      true_labels.extend(labels.numpy())

  probs_g = np.array(probs_g_list)
  probs_b = np.array(probs_b_list)
  probs_ens = (probs_g + probs_b) / 2.0
  true_labels = np.array(true_labels)

  y_true_binary = (true_labels >= 2).astype(int)

  prob_ref_g = np.sum(probs_g[:, 2:], axis=1)
  prob_ref_b = np.sum(probs_b[:, 2:], axis=1)
  prob_ref_ens = np.sum(probs_ens[:, 2:], axis=1)

  thresholds_g = [
      float(t) for t in ckpt_g.get("thresholds", [0.5, 1.5, 2.5, 3.5])
  ]
  thresholds_b = [
      float(t) for t in ckpt_b.get("thresholds", [0.5, 1.5, 2.5, 3.5])
  ]

  rounder_g = OptimizedRounder()
  rounder_g.coef_ = thresholds_g
  exp_g = np.sum(probs_g * np.arange(5), axis=1)
  preds_bin_g = (rounder_g.predict(exp_g) >= 2).astype(int)

  rounder_b = OptimizedRounder()
  rounder_b.coef_ = thresholds_b
  exp_b = np.sum(probs_b * np.arange(5), axis=1)
  preds_bin_b = (rounder_b.predict(exp_b) >= 2).astype(int)

  exp_ens = np.sum(probs_ens * np.arange(5), axis=1)
  preds_bin_ens = (rounder_g.predict(exp_ens) >= 2).astype(int)

  metrics_b = calculate_clinical_metrics(
      y_true_binary, preds_bin_b, prob_ref_b
  )
  metrics_g = calculate_clinical_metrics(
      y_true_binary, preds_bin_g, prob_ref_g
  )
  metrics_ens = calculate_clinical_metrics(
      y_true_binary, preds_bin_ens, prob_ref_ens
  )

  report = "=" * 80 + "\n"
  report += "BINARY CLINICAL REFERRAL SCREENING BENCHMARK\n"
  report += "=" * 80 + "\n"
  report += f"{'Model':<22} | {'AUC-ROC':<8} | {'Sensitivity':<11} | {'Specificity':<11} | {'PPV':<7} | {'NPV':<7} | {'Accuracy':<8}\n"
  report += "-" * 80 + "\n"
  for name, m in [
      ("Baseline RGB", metrics_b),
      ("Proposed GLPCSI", metrics_g),
      ("Dual Ensemble (Final)", metrics_ens),
  ]:
    report += f"{name:<22} | {m['AUC']:<8.4f} | {m['Sensitivity']:<10.2f}% | {m['Specificity']:<10.2f}% | {m['PPV']:<6.2f}% | {m['NPV']:<6.2f}% | {m['Accuracy']:<7.2f}%\n"
  report += "=" * 80 + "\n"

  print(report)

  with open(output_dir / "clinical_referral_metrics.txt", "w") as f:
    f.write(report)

  fpr_b, tpr_b, _ = roc_curve(y_true_binary, prob_ref_b)
  fpr_g, tpr_g, _ = roc_curve(y_true_binary, prob_ref_g)
  fpr_ens, tpr_ens, _ = roc_curve(y_true_binary, prob_ref_ens)

  plt.figure(figsize=(8, 7))
  plt.plot(
      fpr_b,
      tpr_b,
      label=f"Baseline RGB (AUC = {metrics_b['AUC']:.4f})",
      color="gray",
      linestyle="--",
      linewidth=1.8,
  )
  plt.plot(
      fpr_g,
      tpr_g,
      label=f"Proposed GLPCSI (AUC = {metrics_g['AUC']:.4f})",
      color="steelblue",
      linestyle="-.",
      linewidth=2.0,
  )
  plt.plot(
      fpr_ens,
      tpr_ens,
      label=f"Proposed Ensemble (AUC = {metrics_ens['AUC']:.4f})",
      color="crimson",
      linewidth=2.5,
  )
  plt.plot([0, 1], [0, 1], "k:", alpha=0.5)
  plt.xlim([0.0, 1.0])
  plt.ylim([0.0, 1.05])
  plt.xlabel("1 - Specificity (False Positive Rate)", fontsize=12)
  plt.ylabel("Sensitivity (True Positive Rate)", fontsize=12)
  plt.title(
      "Receiver Operating Characteristic (ROC)", fontsize=13, fontweight="bold"
  )
  plt.legend(loc="lower right", fontsize=11)
  plt.grid(True, linestyle="--", alpha=0.6)
  plt.tight_layout()
  plt.savefig(output_dir / "clinical_referral_roc_curve.png", dpi=300)
  plt.close()

  print(f"✓ Outputs saved to {output_dir}")


if __name__ == "__main__":
  main()
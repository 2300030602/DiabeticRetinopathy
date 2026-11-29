from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from src.data_pipeline.preprocessing import val_transforms
from src.models.efficientnet_b5 import create_efficientnet_b5, get_device
from src.utils.config import get_environment_paths
import torch

CLASS_NAMES = [
    "0 - No DR",
    "1 - Mild",
    "2 - Moderate",
    "3 - Severe",
    "4 - Proliferative",
]


class GradCAM:

  def __init__(self, model, target_layer):
    self.model = model
    self.target_layer = target_layer
    self.gradients = None
    self.activations = None

    self.target_layer.register_forward_hook(self._save_activations)
    self.target_layer.register_full_backward_hook(self._save_gradients)

  def _save_activations(self, module, input, output):
    self.activations = output

  def _save_gradients(self, module, grad_input, grad_output):
    self.gradients = grad_output[0]

  def generate(self, input_tensor, target_class=None):
    self.model.eval()
    output = self.model(input_tensor)

    if target_class is None:
      target_class = output.argmax(dim=1).item()

    self.model.zero_grad()
    loss = output[0, target_class]
    loss.backward()

    weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
    cam = (
        torch.sum(weights * self.activations, dim=1)
        .squeeze()
        .cpu()
        .detach()
        .numpy()
    )

    cam = np.maximum(cam, 0)
    if np.max(cam) > 0:
      cam = cam / np.max(cam)
    cam = cv2.resize(cam, (456, 456))
    return cam, target_class


def apply_heatmap(cam, original_img):
  heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
  heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
  original_np = np.array(original_img.resize((456, 456)))
  overlay = np.float32(heatmap) * 0.4 + np.float32(original_np) * 0.6
  return np.uint8(np.clip(overlay, 0, 255))


def main():
  paths = get_environment_paths()
  project_dir = paths["PROJECT_DIR"]
  device = get_device()
  print(f"Generating Grad-CAM on device: {device}")

  test_csv = paths["SPLIT_DIR"] / "test.csv"
  df = pd.read_csv(test_csv)

  sample_rows = []
  for grade in range(5):
    grade_subset = df[df["diagnosis"] == grade]
    if not grade_subset.empty:
      sample_rows.append(grade_subset.iloc[0])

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

  ckpt_base = (
      project_dir
      / "checkpoints"
      / "efficientnet_b5_baseline"
      / "best_efficientnet_b5_baseline.pth"
  )
  if not ckpt_base.exists():
    ckpt_base = (
        project_dir
        / "checkpoints"
        / "baseline"
        / "best_efficientnet_b5_baseline.pth"
    )

  model_g = create_efficientnet_b5(pretrained=False).to(device)
  saved_g = torch.load(ckpt_glpcsi, map_location=device, weights_only=False)
  model_g.load_state_dict(
      saved_g["model_state_dict"] if "model_state_dict" in saved_g else saved_g
  )

  model_b = create_efficientnet_b5(pretrained=False).to(device)
  saved_b = torch.load(ckpt_base, map_location=device, weights_only=False)
  model_b.load_state_dict(
      saved_b["model_state_dict"] if "model_state_dict" in saved_b else saved_b
  )

  cam_g = GradCAM(model_g, model_g.features[-1])
  cam_b = GradCAM(model_b, model_b.features[-1])

  fig, axes = plt.subplots(5, 4, figsize=(18, 22))
  fig.suptitle(
      "Visual Interpretability Comparison: Baseline RGB vs. Proposed GLPCSI"
      " (Grad-CAM)",
      fontsize=18,
      y=0.995,
  )

  col_titles = [
      "Raw RGB Image",
      "Baseline RGB Grad-CAM",
      "GLPCSI Enhanced Image",
      "Proposed GLPCSI Grad-CAM",
  ]
  for col_idx, title in enumerate(col_titles):
    axes[0, col_idx].set_title(title, fontsize=14, pad=10, fontweight="bold")

  for row_idx, row in enumerate(sample_rows):
    img_id = f"{row['id_code']}.png"
    grade = int(row["diagnosis"])

    rgb_path = paths["RGB_DIR"] / img_id
    glpcsi_path = paths["GLPCSI_DIR"] / img_id

    pil_rgb = Image.open(rgb_path).convert("RGB")
    pil_glpcsi = Image.open(glpcsi_path).convert("RGB")

    tensor_rgb = val_transforms(pil_rgb).unsqueeze(0).to(device)
    tensor_glpcsi = val_transforms(pil_glpcsi).unsqueeze(0).to(device)

    cam_mask_b, pred_b = cam_b.generate(tensor_rgb, target_class=grade)
    cam_mask_g, pred_g = cam_g.generate(tensor_glpcsi, target_class=grade)

    overlay_b = apply_heatmap(cam_mask_b, pil_rgb)
    overlay_g = apply_heatmap(cam_mask_g, pil_glpcsi)

    axes[row_idx, 0].imshow(pil_rgb.resize((456, 456)))
    axes[row_idx, 0].set_ylabel(
        f"True Grade {grade}\n({CLASS_NAMES[grade].split(' - ')[1]})",
        fontsize=12,
        fontweight="bold",
    )
    axes[row_idx, 0].axis("on")
    axes[row_idx, 0].set_xticks([])
    axes[row_idx, 0].set_yticks([])

    axes[row_idx, 1].imshow(overlay_b)
    axes[row_idx, 1].set_xlabel(
        f"Pred: {CLASS_NAMES[pred_b].split(' - ')[1]}", fontsize=11
    )
    axes[row_idx, 1].set_xticks([])
    axes[row_idx, 1].set_yticks([])

    axes[row_idx, 2].imshow(pil_glpcsi.resize((456, 456)))
    axes[row_idx, 2].axis("off")

    axes[row_idx, 3].imshow(overlay_g)
    axes[row_idx, 3].set_xlabel(
        f"Pred: {CLASS_NAMES[pred_g].split(' - ')[1]}", fontsize=11
    )
    axes[row_idx, 3].set_xticks([])
    axes[row_idx, 3].set_yticks([])

  plt.tight_layout()
  output_dir = project_dir / "results" / "ensemble_improved"
  output_dir.mkdir(parents=True, exist_ok=True)
  save_path = output_dir / "gradcam_comparison_grades_0_to_4.png"
  plt.savefig(save_path, dpi=300, bbox_inches="tight")
  plt.close()
  print(f"✓ Grad-CAM figure saved to: {save_path}")


if __name__ == "__main__":
  main()
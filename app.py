import hashlib
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from torchvision.models import efficientnet_b5

from src.models.efficientnet_b5 import get_device

# --- Page Config ---
st.set_page_config(
    page_title="RetinaScan AI | Clinical DR Triage",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- Custom Medical UI Styling ---
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0284c7 100%);
        padding: 1.6rem 2rem;
        border-radius: 14px;
        color: #ffffff;
        margin-bottom: 1.4rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.15);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #e0f2fe;
    }
    .kpi-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #64748b;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.35rem;
        font-weight: 700;
        color: #0f172a;
    }
    .triage-refer {
        background: linear-gradient(90deg, #fef2f2 0%, #fee2e2 100%);
        border-left: 6px solid #dc2626;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        color: #7f1d1d;
        margin: 1rem 0 1.2rem 0;
    }
    .triage-safe {
        background: linear-gradient(90deg, #f0fdf4 0%, #dcfce7 100%);
        border-left: 6px solid #16a34a;
        padding: 1.1rem 1.4rem;
        border-radius: 10px;
        color: #14532d;
        margin: 1rem 0 1.2rem 0;
    }
    .img-card-title {
        font-size: 0.9rem;
        font-weight: 600;
        color: #334155;
        margin-bottom: 0.35rem;
        text-align: center;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- Constants ---
IMAGE_SIZE = 456
GRADE_NAMES = [
    "Grade 0 — No DR",
    "Grade 1 — Mild DR",
    "Grade 2 — Moderate DR",
    "Grade 3 — Severe DR",
    "Grade 4 — Proliferative DR",
]
GRADE_DESCRIPTIONS = [
    "No visible retinal microaneurysms or microvascular abnormalities.",
    (
        "Microaneurysms only; low risk of short-term vision-threatening"
        " progression."
    ),
    (
        "Microaneurysms, dot/blot hemorrhages, or hard exudates; specialist"
        " review advised."
    ),
    (
        "Extensive intraretinal hemorrhages or venous beading; prompt"
        " ophthalmologist referral."
    ),
    (
        "Neovascularization or vitreous/preretinal hemorrhage; urgent"
        " specialist care required."
    ),
]

# Paste your 64-character SHA-256 digests from Step 1 below
MODEL_SHA256 = {
    "glpcsi": (
        "9a27d2c3d78668954e4e5ffbb018b5868545b9a51b055e5ddcdfa5712acffed7"
    ),
    "rgb": "026563e9d316525f62e735a372827fe8b37b3263d5e95df98e914e1b8e85522f",
    "meta": (
        "5577971471f310fc0c8ac9877d02ee83b71de4d6e81552c99bba7d1a8bb33f05"
    ),
}

INFER_TRANSFORMS = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


# --- Security Verification (REQ-S03 / TC-08) ---
def verify_sha256(filepath: Path, expected_hash: str) -> bool:
  if not expected_hash or expected_hash.startswith("PASTE_"):
    return False
  sha256 = hashlib.sha256()
  with open(filepath, "rb") as f:
    for chunk in iter(lambda: f.read(8192), b""):
      sha256.update(chunk)
  if sha256.hexdigest() != expected_hash.strip().lower():
    raise RuntimeError(
        f"Security Audit Failed: SHA-256 mismatch for {filepath.name}!"
    )
  return True


# --- Preprocessing Pipeline ---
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


def preprocess_dual_streams(img_bgr: np.ndarray):
  cropped = crop_retina_square(img_bgr, margin=5)
  rgb_img = cv2.cvtColor(
      cv2.resize(cropped, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA),
      cv2.COLOR_BGR2RGB,
  )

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

  glpcsi_img = cv2.resize(
      np.dstack([l_enhanced, green_stretched, lesion_channel]),
      (IMAGE_SIZE, IMAGE_SIZE),
      interpolation=cv2.INTER_AREA,
  )

  channels = {
      "l_clahe": cv2.resize(l_enhanced, (IMAGE_SIZE, IMAGE_SIZE)),
      "green_stretched": cv2.resize(green_stretched, (IMAGE_SIZE, IMAGE_SIZE)),
      "black_tophat": cv2.resize(lesion_channel, (IMAGE_SIZE, IMAGE_SIZE)),
  }
  return rgb_img, glpcsi_img, channels


# --- Model Loading & Inference ---
@st.cache_resource
def load_screening_models():
  device = get_device()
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

  meta_path = base_dir / "stacking_meta_clf.joblib"

  # Verify SHA-256 checksums prior to loading weights
  v_g = verify_sha256(path_glpcsi, MODEL_SHA256["glpcsi"])
  v_b = verify_sha256(path_rgb, MODEL_SHA256["rgb"])
  v_m = verify_sha256(meta_path, MODEL_SHA256["meta"])
  hashes_verified = all([v_g, v_b, v_m])

  model_g = efficientnet_b5(weights=None)
  model_g.classifier[1] = nn.Linear(model_g.classifier[1].in_features, 5)
  ckpt_g = torch.load(path_glpcsi, map_location=device, weights_only=False)
  model_g.load_state_dict(
      ckpt_g["model_state_dict"] if "model_state_dict" in ckpt_g else ckpt_g
  )
  model_g.to(device).eval()

  model_b = efficientnet_b5(weights=None)
  model_b.classifier[1] = nn.Linear(model_b.classifier[1].in_features, 5)
  ckpt_b = torch.load(path_rgb, map_location=device, weights_only=False)
  model_b.load_state_dict(
      ckpt_b["model_state_dict"] if "model_state_dict" in ckpt_b else ckpt_b
  )
  model_b.to(device).eval()

  meta_clf = joblib.load(meta_path)
  return model_g, model_b, meta_clf, device, hashes_verified


def predict_tta_6x(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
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


def compute_gradcam(
    model: nn.Module, tensor: torch.Tensor, target_class: int
) -> np.ndarray:
  gradients, activations = [], []
  target_layer = model.features[-1]

  def f_hook(_, __, out):
    activations.append(out)

  def b_hook(_, __, grad_out):
    gradients.append(grad_out[0])

  h1 = target_layer.register_forward_hook(f_hook)
  h2 = target_layer.register_full_backward_hook(b_hook)

  model.zero_grad()
  output = model(tensor)
  loss = output[0, target_class]
  loss.backward()

  h1.remove()
  h2.remove()

  grad = gradients[0].cpu().data.numpy()[0]
  act = activations[0].cpu().data.numpy()[0]
  weights = np.mean(grad, axis=(1, 2))

  cam = np.zeros(act.shape[1:], dtype=np.float32)
  for i, w in enumerate(weights):
    cam += w * act[i]

  cam = np.maximum(cam, 0)
  if np.max(cam) > 0:
    cam = cam / np.max(cam)
  return cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))


# --- Header Banner ---
st.markdown(
    """
    <div class="hero-banner">
        <h1>👁️ RetinaScan AI — Rural Eye-Care DR Screening</h1>
        <p>Dual-Stream EfficientNet-B5 (RGB + GLPCSI) • 6-Fold Dihedral TTA • Multinomial Stacking • Grad-CAM Explainability</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Sidebar ---
with st.sidebar:
  st.markdown("### ⚙️ Screening Engine")
  model_g, model_b, meta_clf, device, hashes_verified = load_screening_models()
  st.success(f"Hardware Active: **{str(device).upper()}**")
  if hashes_verified:
    st.caption("🔒 SHA-256 Weights Verified | 100% Offline")
  else:
    st.caption("📡 100% Offline Local Inference Mode")
  st.caption("Resolution: `456 × 456 px` | TTA: `6-Fold Dihedral`")

  st.divider()
  st.markdown("### 🩺 Clinical Triage Rules")
  st.markdown("""
- **Non-Referable (Grade 0–1):** Routine 12-month rural camp follow-up.
- **Referable (Grade 2–4):** Refer to base-hospital ophthalmologist.
      """)

  st.divider()
  st.markdown("### 📊 Validated Benchmarks")
  b1, b2 = st.columns(2)
  b1.metric("Multi-Class Acc", "84.36%")
  b2.metric("QWK Score", "0.9081")
  b3, b4 = st.columns(2)
  b3.metric("Referral Sens.", "95.52%")
  b4.metric("AUC-ROC", "0.9865")

# --- Upload Section ---
uploaded_file = st.file_uploader(
    "Upload Color Retinal Fundus Photograph (.png, .jpg, .jpeg)",
    type=["png", "jpg", "jpeg"],
)

if uploaded_file is None:
  st.info(
      "Upload a retinal fundus image above to run automated 5-grade severity"
      " classification, clinical referral triage, and Grad-CAM lesion"
      " localization."
  )
else:
  file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
  img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

  if img_bgr is None:
    st.error("Could not decode image. Please upload a valid PNG or JPG file.")
  else:
    with st.spinner("Running Dual-Stream 6-Fold TTA & Grad-CAM analysis..."):
      rgb_img, glpcsi_img, channels = preprocess_dual_streams(img_bgr)

      t_glpcsi = (
          INFER_TRANSFORMS(Image.fromarray(glpcsi_img)).unsqueeze(0).to(device)
      )
      t_rgb = (
          INFER_TRANSFORMS(Image.fromarray(rgb_img)).unsqueeze(0).to(device)
      )

      with torch.no_grad():
        prob_g = predict_tta_6x(model_g, t_glpcsi).cpu().numpy()
        prob_b = predict_tta_6x(model_b, t_rgb).cpu().numpy()
        prob_ens = meta_clf.predict_proba(np.hstack([prob_g, prob_b]))[0]

      grade = int(np.argmax(prob_ens))
      exp_score = float(np.sum(prob_ens * np.arange(5)))
      is_referable = grade >= 2
      referral_prob = float(np.sum(prob_ens[2:])) * 100

      cam_mask = compute_gradcam(model_g, t_glpcsi, target_class=grade)
      heatmap = cv2.cvtColor(
          cv2.applyColorMap(np.uint8(255 * cam_mask), cv2.COLORMAP_JET),
          cv2.COLOR_BGR2RGB,
      )

    # --- Triage Alert Card ---
    if is_referable:
      st.markdown(
          f"""
          <div class="triage-refer">
              <strong style="font-size:1.1rem;">⚠️ REFERABLE DIABETIC RETINOPATHY DETECTED ({GRADE_NAMES[grade]})</strong><br>
              <span><b>Clinical Action:</b> Refer patient to specialist ophthalmologist • <b>Referable Confidence:</b> {referral_prob:.2f}%</span><br>
              <small>{GRADE_DESCRIPTIONS[grade]}</small>
          </div>
          """,
          unsafe_allow_html=True,
      )
    else:
      st.markdown(
          f"""
          <div class="triage-safe">
              <strong style="font-size:1.1rem;">✅ NON-REFERABLE SCREENING RESULT ({GRADE_NAMES[grade]})</strong><br>
              <span><b>Clinical Action:</b> Routine 12-month follow-up • <b>Non-Referable Confidence:</b> {100 - referral_prob:.2f}%</span><br>
              <small>{GRADE_DESCRIPTIONS[grade]}</small>
          </div>
          """,
          unsafe_allow_html=True,
      )

    # --- 4 Styled KPI Cards ---
    k1, k2, k3, k4 = st.columns(4)
    with k1:
      st.markdown(
          '<div class="kpi-card"><div class="kpi-label">Predicted'
          ' Severity</div><div'
          f' class="kpi-value">{GRADE_NAMES[grade].split("—")[0].strip()}</div></div>',
          unsafe_allow_html=True,
      )
    with k2:
      st.markdown(
          '<div class="kpi-card"><div class="kpi-label">Top Class'
          ' Confidence</div><div'
          f' class="kpi-value">{prob_ens[grade]*100:.1f}%</div></div>',
          unsafe_allow_html=True,
      )
    with k3:
        st.markdown(
            '<div class="kpi-card"><div class="kpi-label">Continuous'
            ' Severity</div><div'
            f' class="kpi-value">{exp_score:.2f} / 4.00</div></div>',
            unsafe_allow_html=True,
        )
    with k4:
      triage_tag = "REFERABLE" if is_referable else "NON-REFERABLE"
      st.markdown(
          '<div class="kpi-card"><div class="kpi-label">Triage'
          f' Decision</div><div class="kpi-value">{triage_tag}</div></div>',
          unsafe_allow_html=True,
      )

    st.markdown("<br>", unsafe_allow_html=True)

    # --- Organized Tabs ---
    tab1, tab2 = st.tabs(
        ["🔬 Visual Diagnostic & Grad-CAM", "🧬 GLPCSI Channel Breakdown"]
    )

    with tab1:
      opacity = st.slider(
          "Adjust Grad-CAM Lesion Heatmap Overlay Opacity",
          min_value=0.0,
          max_value=1.0,
          value=0.45,
          step=0.05,
      )
      overlay = np.uint8(
          np.clip(
              (1 - opacity) * rgb_img.astype(float)
              + opacity * heatmap.astype(float),
              0,
              255,
          )
      )

      v1, v2, v3 = st.columns(3)
      with v1:
        st.markdown(
            '<div class="img-card-title">1. Cropped Standard RGB'
            ' (456×456)</div>',
            unsafe_allow_html=True,
        )
        st.image(rgb_img, use_container_width=True)
      with v2:
        st.markdown(
            '<div class="img-card-title">2. GLPCSI Feature Composite'
            ' (456×456)</div>',
            unsafe_allow_html=True,
        )
        st.image(glpcsi_img, use_container_width=True)
      with v3:
        st.markdown(
            '<div class="img-card-title">3. Grad-CAM Lesion Attention'
            f' ({GRADE_NAMES[grade].split("—")[0].strip()})</div>',
            unsafe_allow_html=True,
        )
        st.image(overlay, use_container_width=True)

      st.markdown("#### Calibrated 5-Grade Probability Distribution")
      c_chart, c_table = st.columns([2, 1])
      chart_df = pd.DataFrame(
          {"Probability (%)": np.round(prob_ens * 100, 2)},
          index=[
              "0: No DR",
              "1: Mild",
              "2: Moderate",
              "3: Severe",
              "4: Proliferative",
          ],
      )
      with c_chart:
        st.bar_chart(chart_df, height=240)
      with c_table:
        st.dataframe(chart_df, use_container_width=True)

    with tab2:
      st.caption(
          "Internal decomposition of the 3-channel GLPCSI input fed into"
          " Stream B:"
      )
      ch1, ch2, ch3 = st.columns(3)
      with ch1:
        st.markdown(
            '<div class="img-card-title">Channel 1: CLAHE Lightness'
            ' (L*)</div>',
            unsafe_allow_html=True,
        )
        st.image(channels["l_clahe"], use_container_width=True)
      with ch2:
        st.markdown(
            '<div class="img-card-title">Channel 2: Stretched Green'
            ' (Vasculature)</div>',
            unsafe_allow_html=True,
        )
        st.image(channels["green_stretched"], use_container_width=True)
      with ch3:
        st.markdown(
            '<div class="img-card-title">Channel 3: Black Top-Hat'
            ' (Micro-Lesions)</div>',
            unsafe_allow_html=True,
        )
        st.image(channels["black_tophat"], use_container_width=True)
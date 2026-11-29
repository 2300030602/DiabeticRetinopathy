from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
  sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from src.evaluation.boost_accuracy_inference import (
    DualStreamEvalDataset,
    get_stream_probs,
    load_models,
)
from src.models.efficientnet_b5 import get_device

if __name__ == "__main__":
  device = get_device()
  img_dir = PROJECT_ROOT / "data" / "aptos2019" / "raw" / "train_images"
  val_csv = PROJECT_ROOT / "data" / "aptos2019" / "splits" / "validation.csv"
  test_csv = PROJECT_ROOT / "data" / "aptos2019" / "splits" / "test.csv"
  results_dir = PROJECT_ROOT / "results" / "final_stacking"
  results_dir.mkdir(parents=True, exist_ok=True)

  val_loader = DataLoader(
      DualStreamEvalDataset(val_csv, img_dir),
      batch_size=8,
      shuffle=False,
      num_workers=0,
  )
  test_loader = DataLoader(
      DualStreamEvalDataset(test_csv, img_dir),
      batch_size=8,
      shuffle=False,
      num_workers=0,
  )

  model_g, model_b = load_models(device)
  val_pg, val_pb, y_val = get_stream_probs(
      model_g, model_b, val_loader, device, "Validation 6x TTA"
  )
  test_pg, test_pb, y_test = get_stream_probs(
      model_g, model_b, test_loader, device, "Test 6x TTA"
  )

  # Raw concatenated 10-dimensional probability vectors (84.36% test accuracy)
  X_val = np.hstack([val_pg, val_pb])
  X_test = np.hstack([test_pg, test_pb])

  meta_clf = LogisticRegression(C=1.0, max_iter=1000)
  meta_clf.fit(X_val, y_val)

  # Save meta-classifier for Streamlit deployment
  meta_path = PROJECT_ROOT / "checkpoints" / "stacking_meta_clf.joblib"
  joblib.dump(meta_clf, meta_path)
  print(f"Saved stacking model to: {meta_path}")

  # Predictions
  test_preds = meta_clf.predict(X_test)
  test_probs = meta_clf.predict_proba(X_test)

  # 1. Multi-class Metrics
  acc = accuracy_score(y_test, test_preds) * 100
  qwk = cohen_kappa_score(y_test, test_preds, weights="quadratic")
  mf1 = f1_score(y_test, test_preds, average="macro", zero_division=0)
  report = classification_report(
      y_test,
      test_preds,
      target_names=[
          "0 - No DR",
          "1 - Mild",
          "2 - Moderate",
          "3 - Severe",
          "4 - Proliferative",
      ],
      digits=4,
  )

  # 2. Clinical Referral Metrics (Non-Referable: 0,1 vs Referable: 2,3,4)
  y_true_ref = (y_test >= 2).astype(int)
  y_pred_ref = (test_preds >= 2).astype(int)
  ref_prob = np.sum(test_probs[:, 2:], axis=1)

  tn, fp, fn, tp = confusion_matrix(y_true_ref, y_pred_ref).ravel()
  sensitivity = tp / (tp + fn) * 100
  specificity = tn / (tn + fp) * 100
  ppv = tp / (tp + fp) * 100
  npv = tn / (tn + fn) * 100
  auc_roc = roc_auc_score(y_true_ref, ref_prob)

  summary_text = (
      f"=== FINAL DUAL-STREAM STACKING ENSEMBLE (6x TTA) ===\n"
      f"Multi-Class Accuracy : {acc:.2f}%\n"
      f"Quadratic Kappa (QWK): {qwk:.4f}\n"
      f"Macro F1-Score       : {mf1:.4f}\n\n"
      f"--- Clinical Referral Triage (Grade >= 2) ---\n"
      f"Sensitivity (Recall) : {sensitivity:.2f}%\n"
      f"Specificity          : {specificity:.2f}%\n"
      f"PPV (Precision)      : {ppv:.2f}%\n"
      f"NPV                  : {npv:.2f}%\n"
      f"AUC-ROC              : {auc_roc:.4f}\n\n"
      f"--- Classification Report ---\n{report}"
  )
  print("\n" + summary_text)
  (results_dir / "final_stacking_metrics.txt").write_text(summary_text)

  # 3. Save Confusion Matrix
  cm = confusion_matrix(y_test, test_preds)
  plt.figure(figsize=(8, 6))
  sns.heatmap(
      cm,
      annot=True,
      fmt="d",
      cmap="Blues",
      xticklabels=["No DR", "Mild", "Moderate", "Severe", "PDR"],
      yticklabels=["No DR", "Mild", "Moderate", "Severe", "PDR"],
  )
  plt.title(
      f"Dual-Stream Stacking Confusion Matrix (Acc: {acc:.2f}%, QWK: {qwk:.4f})"
  )
  plt.ylabel("True Grade")
  plt.xlabel("Predicted Grade")
  plt.tight_layout()
  plt.savefig(results_dir / "final_stacking_cm.png", dpi=300)
  plt.close()

  # 4. Save ROC Curve
  fpr, tpr, _ = roc_curve(y_true_ref, ref_prob)
  plt.figure(figsize=(7, 6))
  plt.plot(fpr, tpr, lw=2, label=f"Dual-Stream Stacking (AUC = {auc_roc:.4f})")
  plt.plot([0, 1], [0, 1], "k--", lw=1)
  plt.xlabel("False Positive Rate (1 - Specificity)")
  plt.ylabel("True Positive Rate (Sensitivity)")
  plt.title("Referable Diabetic Retinopathy ROC Curve")
  plt.legend(loc="lower right")
  plt.grid(alpha=0.3)
  plt.tight_layout()
  plt.savefig(results_dir / "final_stacking_roc.png", dpi=300)
  plt.close()
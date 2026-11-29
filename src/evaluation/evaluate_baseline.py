from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from tqdm import tqdm

from src.data_pipeline.dataset import test_loader

from src.models.resnet50_baseline import (
    create_resnet50_baseline,
    get_device
)


# ==================================================
# Configuration
# ==================================================

CLASS_NAMES = [
    "No DR",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative DR"
]


# ==================================================
# Project paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]


MODEL_PATH = (
    BASE_DIR /
    "checkpoints" /
    "baseline" /
    "best_resnet50_baseline.pth"
)


RESULTS_DIR = (
    BASE_DIR /
    "results" /
    "baseline"
)


RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


METRICS_PATH = (
    RESULTS_DIR /
    "evaluation_metrics.txt"
)


REPORT_PATH = (
    RESULTS_DIR /
    "classification_report.txt"
)


CONFUSION_MATRIX_PATH = (
    RESULTS_DIR /
    "confusion_matrix.png"
)


# ==================================================
# Device
# ==================================================

device = get_device()

print("=" * 60)
print("DEVICE:", device)
print("=" * 60)


# ==================================================
# Check model
# ==================================================

if not MODEL_PATH.exists():

    raise FileNotFoundError(
        f"Model not found:\n{MODEL_PATH}"
    )


# ==================================================
# Create model
# ==================================================

model = create_resnet50_baseline()

model = model.to(device)


# ==================================================
# Load trained weights
# ==================================================

model.load_state_dict(
    torch.load(
        MODEL_PATH,
        map_location=device
    )
)


model.eval()


print(
    "\nModel loaded successfully:"
)

print(
    MODEL_PATH
)


# ==================================================
# Evaluation
# ==================================================

all_labels = []
all_predictions = []


print("\nEvaluating model...")


with torch.no_grad():

    test_progress = tqdm(
        test_loader,
        desc="Testing",
        unit="batch"
    )


    for images, labels in test_progress:

        images = images.to(device)
        labels = labels.to(device)


        # Forward pass
        outputs = model(images)


        # Get predicted class
        _, predictions = torch.max(
            outputs,
            1
        )


        # Store predictions
        all_labels.extend(
            labels.cpu().numpy()
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )


# ==================================================
# Convert to NumPy
# ==================================================

all_labels = np.array(
    all_labels
)

all_predictions = np.array(
    all_predictions
)


# ==================================================
# Calculate metrics
# ==================================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)


precision = precision_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


recall = recall_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro",
    zero_division=0
)


# ==================================================
# Print evaluation results
# ==================================================

print()
print("=" * 60)
print("EVALUATION RESULTS")
print("=" * 60)

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1-score : {f1:.4f}"
)


# ==================================================
# Classification report
# ==================================================

report = classification_report(
    all_labels,
    all_predictions,
    target_names=CLASS_NAMES,
    zero_division=0
)


print()
print("=" * 60)
print("CLASSIFICATION REPORT")
print("=" * 60)

print(report)


# ==================================================
# Save evaluation metrics
# ==================================================

with open(
    METRICS_PATH,
    "w"
) as file:

    file.write(
        "ResNet50 Baseline Evaluation\n"
    )

    file.write(
        "============================\n\n"
    )

    file.write(
        f"Accuracy : {accuracy:.4f}\n"
    )

    file.write(
        f"Precision: {precision:.4f}\n"
    )

    file.write(
        f"Recall   : {recall:.4f}\n"
    )

    file.write(
        f"F1-score : {f1:.4f}\n"
    )


# ==================================================
# Save classification report
# ==================================================

with open(
    REPORT_PATH,
    "w"
) as file:

    file.write(report)


# ==================================================
# Confusion matrix
# ==================================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)


plt.figure(
    figsize=(8, 6)
)


sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=CLASS_NAMES,
    yticklabels=CLASS_NAMES
)


plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.title(
    "ResNet50 Baseline Confusion Matrix"
)


plt.tight_layout()


plt.savefig(
    CONFUSION_MATRIX_PATH,
    dpi=150,
    bbox_inches="tight"
)


plt.show()


# ==================================================
# Complete
# ==================================================

print()
print("=" * 60)
print("EVALUATION COMPLETED")
print("=" * 60)

print(
    "Evaluation metrics:",
    METRICS_PATH
)

print(
    "Classification report:",
    REPORT_PATH
)

print(
    "Confusion matrix:",
    CONFUSION_MATRIX_PATH
)
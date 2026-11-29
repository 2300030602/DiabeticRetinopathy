import argparse
import os
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import cohen_kappa_score
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

RANDOM_SEED = 42

def set_seed(seed=RANDOM_SEED):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

set_seed(RANDOM_SEED)

from src.models.efficientnet_b5 import create_efficientnet_b5, get_device
from src.training.loss_and_optimizer import FocalLoss, OptimizedRounder
from src.utils.config import get_environment_paths

parser = argparse.ArgumentParser()
parser.add_argument("--mode", type=str, default="glpcsi", choices=["glpcsi", "baseline"])
args = parser.parse_args()

PATHS = get_environment_paths()
PROJECT_DIR = PATHS["PROJECT_DIR"]

if args.mode == "glpcsi":
    from src.data_pipeline.dataset import train_loader, validation_loader
    CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "efficientnet_b5_glpcsi"
    RESULTS_DIR = PROJECT_DIR / "results" / "efficientnet_b5_glpcsi"
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_efficientnet_b5.pth"
    HISTORY_PATH = RESULTS_DIR / "training_history.csv"
else:
    from src.data_pipeline.dataset_baseline import train_loader, validation_loader
    CHECKPOINT_DIR = PROJECT_DIR / "checkpoints" / "efficientnet_b5_baseline"
    RESULTS_DIR = PROJECT_DIR / "results" / "efficientnet_b5_baseline"
    BEST_MODEL_PATH = CHECKPOINT_DIR / "best_efficientnet_b5_baseline.pth"
    HISTORY_PATH = RESULTS_DIR / "training_history_baseline.csv"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TOTAL_EPOCHS = 50
WARMUP_EPOCHS = 3
FINE_TUNE_EPOCHS = TOTAL_EPOCHS - WARMUP_EPOCHS
PATIENCE = 6

LR_CLASSIFIER = 1e-4
LR_BACKBONE = 1e-5

device = get_device()
print("=" * 65)
print(f"PIPELINE: {args.mode.upper()} TRAINING")
print(f"Max Epochs: {TOTAL_EPOCHS} (Warmup: {WARMUP_EPOCHS}, Decay: {FINE_TUNE_EPOCHS}) | Patience: {PATIENCE}")
print(f"Target Save Checkpoint: {BEST_MODEL_PATH}")
print("=" * 65)

model = create_efficientnet_b5(pretrained=True).to(device)
criterion = FocalLoss(gamma=2.0)

# Warmup setup: Freeze backbone
for param in model.features.parameters():
    param.requires_grad = False
for param in model.classifier.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.classifier.parameters(), lr=LR_CLASSIFIER)
scheduler = None

best_val_qwk = -1.0
epochs_no_improve = 0
history = []

for epoch in range(TOTAL_EPOCHS):
    if epoch == WARMUP_EPOCHS:
        print("\n" + "=" * 65)
        print("--> Unfreezing backbone & initializing Cosine Annealing (eta_min=1e-6)")
        print("=" * 65)
        for param in model.features.parameters():
            param.requires_grad = True
        optimizer = torch.optim.Adam([
            {"params": model.features.parameters(), "lr": LR_BACKBONE},
            {"params": model.classifier.parameters(), "lr": LR_CLASSIFIER}
        ])
        scheduler = CosineAnnealingLR(optimizer, T_max=FINE_TUNE_EPOCHS, eta_min=1e-6)

    phase = "Warmup" if epoch < WARMUP_EPOCHS else "Fine-Tuning"
    print(f"\nEPOCH {epoch + 1}/{TOTAL_EPOCHS} [{phase}]")

    model.train()
    running_train_loss = 0.0
    train_preds, train_targets = [], []

    for images, labels in tqdm(train_loader, desc="Training"):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        train_preds.extend(preds.cpu().numpy())
        train_targets.extend(labels.cpu().numpy())

    if scheduler:
        scheduler.step()

    train_loss = running_train_loss / len(train_targets)
    train_qwk = cohen_kappa_score(train_targets, train_preds, weights="quadratic")

    model.eval()
    running_val_loss = 0.0
    val_probs_list, val_targets = [], []

    with torch.no_grad():
        for images, labels in tqdm(validation_loader, desc="Validation"):
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_val_loss += loss.item() * images.size(0)

            probs = torch.softmax(outputs, dim=1)
            val_probs_list.extend(probs.cpu().numpy())
            val_targets.extend(labels.cpu().numpy())

    val_loss = running_val_loss / len(val_targets)
    val_probs = np.array(val_probs_list)
    val_targets = np.array(val_targets)

    # Argmax baseline evaluation
    val_preds_std = np.argmax(val_probs, axis=1)
    val_qwk_std = cohen_kappa_score(val_targets, val_preds_std, weights="quadratic")

    # Ordinal Nelder-Mead threshold search
    val_exp = np.sum(val_probs * np.arange(5), axis=1)
    rounder = OptimizedRounder()
    rounder.fit(val_exp, val_targets)
    val_preds_opt = rounder.predict(val_exp)
    val_qwk_opt = cohen_kappa_score(val_targets, val_preds_opt, weights="quadratic")

    tracked_qwk = max(val_qwk_std, val_qwk_opt)
    print(f"Train Loss: {train_loss:.4f} | Train QWK: {train_qwk:.4f}")
    print(f"Val Loss  : {val_loss:.4f} | Val QWK (Argmax): {val_qwk_std:.4f} | Val QWK (Optimized): {val_qwk_opt:.4f}")
    print(f"Fitted Cutoffs: {[round(c, 3) for c in rounder.coef_]}")

    history.append({
        "epoch": epoch + 1, "phase": phase,
        "train_loss": train_loss, "train_qwk": train_qwk,
        "val_loss": val_loss, "val_qwk_argmax": val_qwk_std,
        "val_qwk_optimized": val_qwk_opt
    })

    if tracked_qwk > best_val_qwk:
        best_val_qwk = tracked_qwk
        epochs_no_improve = 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "thresholds": rounder.coef_,
            "best_val_qwk": best_val_qwk
        }, BEST_MODEL_PATH)
        print(f"✓ Saved peak checkpoint (Val QWK: {best_val_qwk:.4f})")
    else:
        if epoch >= WARMUP_EPOCHS:
            epochs_no_improve += 1
            print(f"No validation improvement for {epochs_no_improve}/{PATIENCE} fine-tuning epochs.")
            if epochs_no_improve >= PATIENCE:
                print(f"--> Early stopping triggered at epoch {epoch + 1}.")
                break

pd.DataFrame(history).to_csv(HISTORY_PATH, index=False)
print(f"Done. Best Validation QWK achieved: {best_val_qwk:.4f}")
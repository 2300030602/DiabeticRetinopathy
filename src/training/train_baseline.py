from pathlib import Path

import pandas as pd
import torch
import torch.nn as nn
from tqdm import tqdm

from src.data_pipeline.dataset import (
    train_loader,
    validation_loader
)

from src.models.resnet50_baseline import (
    create_resnet50_baseline,
    get_device
)


# ==================================================
# Configuration
# ==================================================

LEARNING_RATE = 0.0001
EPOCHS = 10


# ==================================================
# Project paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[2]

CHECKPOINT_DIR = (
    BASE_DIR /
    "checkpoints" /
    "baseline"
)

RESULTS_DIR = (
    BASE_DIR /
    "results" /
    "baseline"
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


BEST_MODEL_PATH = (
    CHECKPOINT_DIR /
    "best_resnet50_baseline.pth"
)

HISTORY_PATH = (
    RESULTS_DIR /
    "training_history.csv"
)


# ==================================================
# Device
# ==================================================

device = get_device()

print("=" * 60)
print("DEVICE:", device)
print("=" * 60)


# ==================================================
# Model
# ==================================================

model = create_resnet50_baseline()

model = model.to(device)


# ==================================================
# Loss
# ==================================================

criterion = nn.CrossEntropyLoss()


# ==================================================
# Optimizer
# ==================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==================================================
# Training history
# ==================================================

history = []


# ==================================================
# Best model
# ==================================================

best_val_loss = float("inf")


# ==================================================
# TRAINING
# ==================================================

for epoch in range(EPOCHS):

    print()
    print("=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 60)


    # --------------------------------------------------
    # Training mode
    # --------------------------------------------------

    model.train()

    running_train_loss = 0.0
    correct_train = 0
    total_train = 0


    train_progress = tqdm(
        train_loader,
        desc="Training",
        unit="batch"
    )


    # --------------------------------------------------
    # Training batches
    # --------------------------------------------------

    for images, labels in train_progress:

        images = images.to(device)
        labels = labels.to(device)


        # Clear previous gradients
        optimizer.zero_grad()


        # Forward pass
        outputs = model(images)


        # Calculate loss
        loss = criterion(
            outputs,
            labels
        )


        # Backpropagation
        loss.backward()


        # Update model parameters
        optimizer.step()


        # --------------------------------------------------
        # Training statistics
        # --------------------------------------------------

        batch_size = images.size(0)

        running_train_loss += (
            loss.item() * batch_size
        )


        _, predicted = torch.max(
            outputs,
            1
        )


        total_train += batch_size

        correct_train += (
            predicted == labels
        ).sum().item()


        current_loss = (
            running_train_loss /
            total_train
        )

        current_accuracy = (
            correct_train /
            total_train
        ) * 100


        train_progress.set_postfix(
            loss=f"{current_loss:.4f}",
            accuracy=f"{current_accuracy:.2f}%"
        )


    # --------------------------------------------------
    # Final training metrics
    # --------------------------------------------------

    train_loss = (
        running_train_loss /
        total_train
    )

    train_accuracy = (
        correct_train /
        total_train
    ) * 100


    # ==================================================
    # VALIDATION
    # ==================================================

    model.eval()

    running_val_loss = 0.0
    correct_val = 0
    total_val = 0


    validation_progress = tqdm(
        validation_loader,
        desc="Validation",
        unit="batch"
    )


    with torch.no_grad():

        for images, labels in validation_progress:

            images = images.to(device)
            labels = labels.to(device)


            # Forward pass
            outputs = model(images)


            # Calculate loss
            loss = criterion(
                outputs,
                labels
            )


            # --------------------------------------------------
            # Validation statistics
            # --------------------------------------------------

            batch_size = images.size(0)

            running_val_loss += (
                loss.item() * batch_size
            )


            _, predicted = torch.max(
                outputs,
                1
            )


            total_val += batch_size

            correct_val += (
                predicted == labels
            ).sum().item()


            current_val_loss = (
                running_val_loss /
                total_val
            )

            current_val_accuracy = (
                correct_val /
                total_val
            ) * 100


            validation_progress.set_postfix(
                loss=f"{current_val_loss:.4f}",
                accuracy=f"{current_val_accuracy:.2f}%"
            )


    # --------------------------------------------------
    # Final validation metrics
    # --------------------------------------------------

    val_loss = (
        running_val_loss /
        total_val
    )

    val_accuracy = (
        correct_val /
        total_val
    ) * 100


    # --------------------------------------------------
    # Store history
    # --------------------------------------------------

    history.append({
        "epoch": epoch + 1,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "validation_loss": val_loss,
        "validation_accuracy": val_accuracy
    })


    # --------------------------------------------------
    # Epoch summary
    # --------------------------------------------------

    print()

    print(
        f"Train Loss     : {train_loss:.4f}"
    )

    print(
        f"Train Accuracy : {train_accuracy:.2f}%"
    )

    print(
        f"Val Loss       : {val_loss:.4f}"
    )

    print(
        f"Val Accuracy   : {val_accuracy:.2f}%"
    )


    # --------------------------------------------------
    # Save best model
    # --------------------------------------------------

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            model.state_dict(),
            BEST_MODEL_PATH
        )

        print(
            "✓ Best model saved"
        )


# ==================================================
# Save training history
# ==================================================

history_df = pd.DataFrame(
    history
)

history_df.to_csv(
    HISTORY_PATH,
    index=False
)


# ==================================================
# Training complete
# ==================================================

print()
print("=" * 60)
print("TRAINING COMPLETED")
print("=" * 60)

print(
    f"Best Validation Loss: {best_val_loss:.4f}"
)

print(
    "Best model:",
    BEST_MODEL_PATH
)

print(
    "Training history:",
    HISTORY_PATH
)
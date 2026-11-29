from pathlib import Path
import random
import numpy as np
import pandas as pd
from PIL import Image
from src.data_pipeline.preprocessing import train_transforms, val_transforms
from src.utils.config import get_environment_paths
import torch
from torch.utils.data import DataLoader, Dataset

RANDOM_SEED = 42


def seed_worker(worker_id):
  worker_seed = RANDOM_SEED + worker_id
  np.random.seed(worker_seed)
  random.seed(worker_seed)


class APTOSBaselineDataset(Dataset):

  def __init__(self, csv_file, img_dir, transform=None):
    self.df = pd.read_csv(csv_file)
    self.img_dir = Path(img_dir)
    self.transform = transform

  def __len__(self):
    return len(self.df)

  def __getitem__(self, idx):
    row = self.df.iloc[idx]
    img_path = self.img_dir / f"{row['id_code']}.png"
    image = Image.open(img_path).convert("RGB")
    label = int(row["diagnosis"])
    if self.transform:
      image = self.transform(image)
    return image, torch.tensor(label, dtype=torch.long)


paths = get_environment_paths()
g = torch.Generator()
g.manual_seed(RANDOM_SEED)

val_csv = (
    paths["SPLIT_DIR"] / "validation.csv"
    if (paths["SPLIT_DIR"] / "validation.csv").exists()
    else paths["SPLIT_DIR"] / "val.csv"
)

train_dataset = APTOSBaselineDataset(
    paths["SPLIT_DIR"] / "train.csv", paths["RGB_DIR"], transform=train_transforms
)
validation_dataset = APTOSBaselineDataset(
    val_csv, paths["RGB_DIR"], transform=val_transforms
)
test_dataset = APTOSBaselineDataset(
    paths["SPLIT_DIR"] / "test.csv", paths["RGB_DIR"], transform=val_transforms
)

train_loader = DataLoader(
    train_dataset,
    batch_size=8,
    shuffle=True,
    worker_init_fn=seed_worker,
    generator=g,
    num_workers=0,
)
validation_loader = DataLoader(
    validation_dataset, batch_size=8, shuffle=False, num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=8, shuffle=False, num_workers=0
)
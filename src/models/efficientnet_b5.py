import torch
import torch.nn as nn
from torchvision.models import EfficientNet_B5_Weights, efficientnet_b5


def get_device():
  """Selects NVIDIA CUDA if available, Apple Silicon GPU (MPS) if on macOS, or CPU."""
  if torch.cuda.is_available():
    return torch.device("cuda")
  elif torch.backends.mps.is_available():
    return torch.device("mps")
  else:
    return torch.device("cpu")


def create_efficientnet_b5(num_classes=5, pretrained=True):
  weights = EfficientNet_B5_Weights.DEFAULT if pretrained else None
  model = efficientnet_b5(weights=weights)

  in_features = model.classifier[1].in_features
  model.classifier[1] = nn.Linear(in_features, num_classes)

  return model
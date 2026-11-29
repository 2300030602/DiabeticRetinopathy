import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 5


def create_resnet50_transfer():

    model = models.resnet50(
        weights=models.ResNet50_Weights.DEFAULT
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    model.fc = nn.Linear(
        model.fc.in_features,
        NUM_CLASSES
    )

    return model


def get_device():

    if torch.backends.mps.is_available():

        return torch.device("mps")

    elif torch.cuda.is_available():

        return torch.device("cuda")

    else:

        return torch.device("cpu")


if __name__ == "__main__":

    device = get_device()

    model = create_resnet50_transfer()

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.fc.parameters(),
        lr=0.0001
    )

    print("=" * 60)
    print("RESNET50 TRANSFER LEARNING")
    print("=" * 60)

    print("Device:", device)

    print("Input shape:", (3, 224, 224))

    print("Output classes:", NUM_CLASSES)

    print("Pretrained weights: ImageNet")

    print("Frozen layers: Yes")

    print("Trainable layer: Final FC layer")

    print("Loss function:", criterion)

    print("Learning rate:", 0.0001)

    trainable_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )

    total_parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("Trainable parameters:", trainable_parameters)

    print("Total parameters:", total_parameters)
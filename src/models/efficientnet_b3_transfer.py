import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 5


def create_efficientnet_b3_transfer():

    model = models.efficientnet_b3(
        weights=models.EfficientNet_B3_Weights.DEFAULT
    )

    for parameter in model.parameters():
        parameter.requires_grad = False

    in_features = model.classifier[1].in_features

    model.classifier[1] = nn.Linear(
        in_features,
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

    model = create_efficientnet_b3_transfer()

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.classifier.parameters(),
        lr=0.0001
    )

    print("=" * 60)
    print("EFFICIENTNET-B3 TRANSFER LEARNING")
    print("=" * 60)

    print("Device:", device)

    print("Input shape:", (3, 224, 224))

    print("Output classes:", NUM_CLASSES)

    print("Pretrained weights: ImageNet")

    print("Frozen layers: Yes")

    print("Trainable layer: Classifier")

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

    print(
        "Trainable parameters:",
        trainable_parameters
    )

    print(
        "Total parameters:",
        total_parameters
    )
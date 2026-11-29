import torch
import torch.nn as nn

from torchvision import models


NUM_CLASSES = 5


def create_resnet50_baseline():

    model = models.resnet50(
        weights=None
    )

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


# --------------------------------------------------
# Test
# --------------------------------------------------

if __name__ == "__main__":

    device = get_device()

    model = create_resnet50_baseline()

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.0001
    )

    print("Device:", device)

    print(
        "Input shape:",
        (3, 224, 224)
    )

    print(
        "Output classes:",
        NUM_CLASSES
    )

    print(
        "Loss function:",
        criterion
    )

    print(
        "Learning rate:",
        0.0001
    )
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes=38, pretrained=True):
    """Build ResNet-18 for plant-disease classification."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes)

    return model
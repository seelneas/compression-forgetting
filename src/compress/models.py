import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

def build_model(num_classes=38, pretrained=True):
    """Build ResNet-18 for plant-disease classification."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    input_features = model.fc.in_features
    model.fc = nn.Linear(input_features, num_classes)

    return model


def build_student_model(num_classes=38, pretrained=True):
    """Build a compact MobileNetV3-Small student for plant-disease classification."""
    weights = MobileNet_V3_Small_Weights.DEFAULT if pretrained else None
    model = mobilenet_v3_small(weights=weights)

    input_features = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(input_features, num_classes)

    return model
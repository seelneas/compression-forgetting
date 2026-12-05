
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch_pruning as tp

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.models import build_model


def main():
    device = torch.device("cpu")

    source_path = Path("checkpoints/resnet18_baseline_epoch1.pt")
    checkpoint = torch.load(
        source_path,
        map_location=device,
        weights_only=False,
    )

    model = build_model(
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    example_inputs = torch.randn(1, 3, 224, 224).to(device)

    ignored_layers = [model.fc]

    pruner = tp.pruner.MagnitudePruner(
        model,
        example_inputs,
        importance=tp.importance.MagnitudeImportance(p=2),
        pruning_ratio=0.10,
        ignored_layers=ignored_layers,
        round_to=8,
    )

    print("Starting structured pruning...")
    pruner.step()

    model.eval()

    output_path = Path(
        "checkpoints/resnet18_structured_10.pt"
    )

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": checkpoint["class_names"],
            "pruning": "dependency_aware_magnitude",
            "requested_pruning_ratio": 0.10,
            "model": model,
        },
        output_path,
    )

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print("\nStructured pruning complete.")
    print(f"Saved: {output_path}")
    print(f"Remaining parameters: {parameters:,}")
    print(f"Model size: {output_path.stat().st_size / (1024 ** 2):.2f} MB")


if __name__ == "__main__":
    main()

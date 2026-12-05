
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.data import build_dataloaders
from src.compress.evaluate import evaluate_model


def main():
    device = torch.device("cpu")

    architecture_checkpoint = torch.load(
        "checkpoints/resnet18_structured_30.pt",
        map_location=device,
        weights_only=False,
    )

    trained_checkpoint = torch.load(
        "checkpoints/resnet18_structured_30_finetuned_epoch3.pt",
        map_location=device,
        weights_only=False,
    )

    model = architecture_checkpoint["model"]
    model.load_state_dict(trained_checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    loaders = build_dataloaders(
        batch_size=32,
        num_workers=0,
    )

    num_classes = len(trained_checkpoint["class_names"])

    for split in ["validation", "plantdoc"]:
        metrics = evaluate_model(
            model,
            loaders[split],
            num_classes,
            device,
        )

        print(f"\n{split.upper()} RESULTS")
        print("-" * 45)
        print(f"Accuracy:       {metrics['accuracy']:.4f}")
        print(f"Macro accuracy: {metrics['macro_accuracy']:.4f}")
        print(f"NLL:            {metrics['nll']:.4f}")
        print(f"ECE:            {metrics['ece']:.4f}")


if __name__ == "__main__":
    main()

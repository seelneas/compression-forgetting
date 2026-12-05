
import torch
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.data import build_dataloaders
from src.compress.models import build_model
from src.compress.evaluate import evaluate_model


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    loaders = build_dataloaders(batch_size=32)

    pruning_levels = [30, 50, 70, 90]

    for level in pruning_levels:
        checkpoint_path = (
            f"checkpoints/resnet18_pruned_{level}.pt"
        )

        checkpoint = torch.load(
            checkpoint_path,
            map_location=device,
            weights_only=False,
        )

        model = build_model(
            num_classes=len(checkpoint["class_names"]),
            pretrained=False,
        )

        model.load_state_dict(checkpoint["model_state_dict"])
        model.to(device)
        model.eval()

        print("\n" + "=" * 55)
        print(f"PRUNING LEVEL: {level}%")
        print("=" * 55)

        for split in ("validation", "plantdoc"):
            metrics = evaluate_model(
                model=model,
                loader=loaders[split],
                num_classes=len(checkpoint["class_names"]),
                device=device,
            )

            print(f"\n{split.upper()} metrics:")
            for key, value in metrics.items():
                print(f"{key}: {value}")


if __name__ == "__main__":
    main()

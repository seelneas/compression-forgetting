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

    checkpoint = torch.load(
        "checkpoints/resnet18_pruned_50.pt",
        map_location=device,
        weights_only=False,
    )
    loaders = build_dataloaders(batch_size=32)

    model = build_model(
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)

    for split in ("validation", "plantdoc"):
        metrics = evaluate_model(
            model=model,
            loader=loaders[split],
            num_classes=len(checkpoint["class_names"]),
            device=device,
        )
        print(f"\n{split} metrics:")
        for key, value in metrics.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

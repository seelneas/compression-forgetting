from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from src.compress.data import build_dataloaders
from src.compress.models import build_model


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    loaders = build_dataloaders(batch_size=16, num_workers=0)
    model = build_model(num_classes=38, pretrained=True).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,
        momentum=0.9,
    )

    model.train()
    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for batch_index, (images, labels) in enumerate(loaders["train"]):
        if batch_index == 20:
            break

        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size

        if (batch_index + 1) % 5 == 0:
            print(
                f"Batch {batch_index + 1}/20 | "
                f"loss={loss.item():.4f}"
            )

    checkpoint_path = Path("checkpoints/pilot_resnet18.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": loaders["class_names"],
            "device_used": str(device),
            "batches_trained": min(20, len(loaders["train"])),
        },
        checkpoint_path,
    )

    print(f"Device: {device}")
    print(f"Examples trained: {total_examples}")
    print(f"Mean training loss: {total_loss / total_examples:.4f}")
    print(f"Training accuracy: {total_correct / total_examples:.4f}")
    print(f"Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    main()

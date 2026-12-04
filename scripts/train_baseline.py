import time
from pathlib import Path

import torch
import torch.nn.functional as F

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.data import build_dataloaders
from src.compress.models import build_model


def sync_device(device):
    # Make MPS timings more accurate by waiting for queued work to finish.
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def main():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    batch_size = 16
    pilot_batches = 10000
    report_every = 10

    loaders = build_dataloaders(batch_size=batch_size, num_workers=0)
    train_loader = loaders["train"]

    model = build_model(num_classes=38, pretrained=True).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.001,
        momentum=0.9,
    )

    total_batches = len(train_loader)
    batches_to_run = min(pilot_batches, total_batches)
    total_examples = 0
    total_loss = 0.0
    total_correct = 0

    print(f"Device: {device}")
    print(f"Training batches: {batches_to_run} of {total_batches}")
    print(f"Batch size: {batch_size}")
    print("Starting pilot...")

    sync_device(device)
    start_time = time.time()

    model.train()

    for batch_index, (images, labels) in enumerate(train_loader):
        if batch_index >= batches_to_run:
            break

        images = images.to(device)
        labels = labels.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()

        batch_size_now = labels.size(0)
        total_examples += batch_size_now
        total_loss += loss.item() * batch_size_now
        total_correct += (logits.argmax(dim=1) == labels).sum().item()

        completed = batch_index + 1

        if completed % report_every == 0 or completed == batches_to_run:
            sync_device(device)
            elapsed = time.time() - start_time
            seconds_per_batch = elapsed / completed
            estimated_total = seconds_per_batch * total_batches
            eta = max(0, estimated_total - elapsed)

            print(
                f"Progress: {completed}/{batches_to_run} pilot batches | "
                f"elapsed: {elapsed / 60:.1f} min | "
                f"estimated full-epoch time: {estimated_total / 60:.1f} min | "
                f"estimated remaining: {eta / 60:.1f} min | "
                f"running loss: {total_loss / total_examples:.4f}"
            )

    checkpoint_path = Path("checkpoints/resnet18_baseline_epoch1.pt")
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "class_names": loaders["class_names"],
            "epoch": 1,
        },
        checkpoint_path,
    )
    print(f"Checkpoint saved: {checkpoint_path}")
        
    sync_device(device)
    elapsed = time.time() - start_time

    print("\nPilot finished.")
    print(f"Examples processed: {total_examples}")
    print(f"Pilot time: {elapsed / 60:.1f} minutes")
    print(f"Mean training loss: {total_loss / total_examples:.4f}")
    print(f"Training accuracy: {total_correct / total_examples:.4f}")
    print(
        "Estimated full-epoch time from pilot: "
        f"{(elapsed / batches_to_run * total_batches) / 60:.1f} minutes"
    )


if __name__ == "__main__":
    main()

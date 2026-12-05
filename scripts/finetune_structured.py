
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.data import build_dataloaders
from src.compress.train import train_one_epoch
from src.compress.evaluate import evaluate_model


def train_with_progress(model, loader, optimizer, device, report_every=10):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    total_batches = len(loader)

    start_time = time.time()

    for batch_index, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = torch.nn.functional.cross_entropy(logits, targets)

        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_examples += batch_size

        completed = batch_index + 1

        if completed % report_every == 0 or completed == total_batches:
            elapsed = time.time() - start_time
            seconds_per_batch = elapsed / completed
            estimated_total = seconds_per_batch * total_batches
            eta = max(0, estimated_total - elapsed)

            print(
                f"Progress: {completed}/{total_batches} batches | "
                f"elapsed: {elapsed / 60:.1f} min | "
                f"estimated remaining: {eta / 60:.1f} min | "
                f"running loss: {total_loss / total_examples:.4f}",
                flush=True,
            )

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "examples": total_examples,
    }


def main():
    device = torch.device(
        "mps" if torch.backends.mps.is_available() else "cpu"
    )

    checkpoint_path = Path("checkpoints/resnet18_structured_10.pt")
    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )

    model = checkpoint["model"]
    model.to(device)

    loaders = build_dataloaders(
        batch_size=32,
        num_workers=0,
    )

    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=0.0001,
        momentum=0.9,
        weight_decay=1e-4,
    )

    epochs = 3

    for epoch in range(epochs):
        print(f"\n{'=' * 55}", flush=True)
        print(f"EPOCH {epoch + 1}/{epochs}", flush=True)
        print(f"{'=' * 55}", flush=True)

        train_metrics = train_with_progress(
            model,
            loaders["train"],
            optimizer,
            device,
            report_every=10,
        )

        print(
            f"\nTraining loss: {train_metrics['loss']:.4f} | "
            f"Training accuracy: {train_metrics['accuracy']:.4f}",
            flush=True,
        )

        model.eval()

        validation_metrics = evaluate_model(
            model,
            loaders["validation"],
            len(checkpoint["class_names"]),
            device,
        )

        print(
            f"Validation accuracy: {validation_metrics['accuracy']:.4f} | "
            f"Macro accuracy: {validation_metrics['macro_accuracy']:.4f} | "
            f"NLL: {validation_metrics['nll']:.4f} | "
            f"ECE: {validation_metrics['ece']:.4f}",
            flush=True,
        )

        output_path = Path(
            f"checkpoints/resnet18_structured_10_finetuned_epoch{epoch + 1}.pt"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": checkpoint["class_names"],
                "pruning": checkpoint["pruning"],
                "requested_pruning_ratio": checkpoint["requested_pruning_ratio"],
                "fine_tuned_epoch": epoch + 1,
            },
            output_path,
        )

        print(f"Saved: {output_path}", flush=True)


if __name__ == "__main__":
    main()

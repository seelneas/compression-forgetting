import time
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.data import build_dataloaders
from src.compress.models import build_model, build_student_model
from src.compress.train import train_distillation_one_epoch


def main():
    torch.manual_seed(42)

    device = torch.device(
        "mps" if torch.backends.mps.is_available()
        else "cuda" if torch.cuda.is_available()
        else "cpu"
    )

    loaders = build_dataloaders(batch_size=16, num_workers=0)

    teacher = build_model(num_classes=38, pretrained=False).to(device)
    teacher_checkpoint = torch.load(
        "checkpoints/resnet18_baseline_epoch1.pt",
        map_location=device,
        weights_only=False,
    )
    teacher.load_state_dict(teacher_checkpoint["model_state_dict"])
    teacher.eval()

    # Load the student trained during epoch 1.
    student_checkpoint_path = Path(
        "checkpoints/mobilenetv3_small_distilled_epoch1.pt"
    )
    student_checkpoint = torch.load(
        student_checkpoint_path,
        map_location=device,
        weights_only=False,
    )

    student = build_student_model(num_classes=38, pretrained=False).to(device)
    student.load_state_dict(student_checkpoint["model_state_dict"])

    optimizer = torch.optim.SGD(
        student.parameters(),
        lr=0.0005,
        momentum=0.9,
    )

    print(f"Device: {device}")
    print(f"Training images: {len(loaders['train'].dataset)}")
    print(f"Training batches per epoch: {len(loaders['train'])}")
    print("Continuing distillation from epoch 1 through epoch 5.")

    for epoch in range(2, 6):
        print(f"\nStarting epoch {epoch}/5...")
        start_time = time.time()

        results = train_distillation_one_epoch(
            teacher=teacher,
            student=student,
            loader=loaders["train"],
            optimizer=optimizer,
            device=device,
            temperature=4.0,
            alpha=0.5,
        )

        elapsed = time.time() - start_time

        checkpoint_path = Path(
            f"checkpoints/mobilenetv3_small_distilled_epoch{epoch}.pt"
        )
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(
            {
                "model_state_dict": student.state_dict(),
                "class_names": loaders["class_names"],
                "epoch": epoch,
                "teacher": "resnet18_baseline_epoch1",
                "temperature": 4.0,
                "alpha": 0.5,
            },
            checkpoint_path,
        )

        print(f"Epoch {epoch} finished.")
        print(f"Training loss: {results['loss']:.4f}")
        print(f"Training accuracy: {results['accuracy']:.4f}")
        print(f"Examples processed: {results['examples']}")
        print(f"Elapsed time: {elapsed / 60:.1f} minutes")
        print(f"Checkpoint saved: {checkpoint_path}")


if __name__ == "__main__":
    main()
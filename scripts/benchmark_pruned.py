
import time
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.models import build_model


def benchmark_latency(model, batch_size, device, warmup=10, repeats=50):
    x = torch.randn(batch_size, 3, 224, 224, device=device)

    with torch.inference_mode():
        for _ in range(warmup):
            model(x)

        timings = []

        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            timings.append(time.perf_counter() - start)

    mean_ms = 1000 * sum(timings) / len(timings)
    return mean_ms, mean_ms / batch_size


def main():
    device = torch.device("cpu")
    pruning_levels = [30, 50, 70, 90]

    for level in pruning_levels:
        checkpoint_path = Path(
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
        model.to(device).eval()

        parameter_count = sum(
            p.numel() for p in model.parameters()
        )

        file_size_mb = (
            checkpoint_path.stat().st_size / (1024 ** 2)
        )

        print("\n" + "=" * 50)
        print(f"PRUNING LEVEL: {level}%")
        print("=" * 50)

        print(f"Device: {device}")
        print(f"Checkpoint size: {file_size_mb:.2f} MB")
        print(f"Parameters: {parameter_count:,}")

        for batch_size in (1, 16):
            batch_ms, per_image_ms = benchmark_latency(
                model, batch_size, device
            )

            print(
                f"Batch {batch_size}: "
                f"{batch_ms:.2f} ms/batch; "
                f"{per_image_ms:.2f} ms/image"
            )


if __name__ == "__main__":
    main()

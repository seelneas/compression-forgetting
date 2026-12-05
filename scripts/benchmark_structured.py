
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def benchmark(model, batch_size, device, warmup=10, runs=50):
    model.eval()

    inputs = torch.randn(
        batch_size, 3, 224, 224, device=device
    )

    with torch.inference_mode():
        for _ in range(warmup):
            model(inputs)

        times = []

        for _ in range(runs):
            start = time.perf_counter()
            model(inputs)
            elapsed = time.perf_counter() - start

            times.append(elapsed)

    average_batch_time = sum(times) / len(times)
    average_image_time = average_batch_time / batch_size

    return average_image_time * 1000


def main():
    device = torch.device("cpu")

    architecture_path = Path(
        "checkpoints/resnet18_structured_10.pt"
    )

    trained_path = Path(
        "checkpoints/resnet18_structured_10_finetuned_epoch3.pt"
    )

    architecture = torch.load(
        architecture_path,
        map_location=device,
        weights_only=False,
    )

    trained = torch.load(
        trained_path,
        map_location=device,
        weights_only=False,
    )

    model = architecture["model"]
    model.load_state_dict(trained["model_state_dict"])
    model.to(device)
    model.eval()

    parameters = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    checkpoint_size = trained_path.stat().st_size / (1024 ** 2)

    print("\nSTRUCTURED MODEL EFFICIENCY")
    print("-" * 45)
    print(f"Checkpoint: {trained_path}")
    print(f"Checkpoint size: {checkpoint_size:.2f} MB")
    print(f"Parameters: {parameters:,}")

    for batch_size in [1, 16]:
        latency = benchmark(
            model,
            batch_size,
            device,
            warmup=10,
            runs=50,
        )

        print(
            f"Batch size {batch_size}: "
            f"{latency:.2f} ms/image"
        )


if __name__ == "__main__":
    main()

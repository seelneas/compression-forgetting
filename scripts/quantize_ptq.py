from pathlib import Path

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
    
import time    
import torch
from torch.ao.quantization import get_default_qconfig_mapping
from torch.ao.quantization.quantize_fx import prepare_fx, convert_fx

from src.compress.data import build_dataloaders
from src.compress.models import build_model
from src.compress.evaluate import evaluate_model


def main():
    device = torch.device("cpu")

    # Use an available CPU quantization backend.
    engines = torch.backends.quantized.supported_engines
    if "qnnpack" not in engines:
        raise RuntimeError(f"QNNPACK is unavailable. Supported engines: {engines}")

    engine = "qnnpack"
    torch.backends.quantized.engine = engine
    print(f"Device: {device}; quantization backend: {engine}")

    checkpoint = torch.load(
        "checkpoints/resnet18_baseline_epoch1.pt",
        map_location=device,
        weights_only=False,
    )
    loaders = build_dataloaders(batch_size=32)

    model = build_model(
        num_classes=len(checkpoint["class_names"]),
        pretrained=False,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()

    qconfig_mapping = get_default_qconfig_mapping(engine)
    example_inputs = (torch.randn(1, 3, 224, 224),)

    prepared = prepare_fx(
        model,
        qconfig_mapping,
        example_inputs,
    )

    # Calibrate with a fixed number of batches from the training split.
    calibration_batches = 100
    print(f"Calibrating with up to {calibration_batches} training batches...")
    with torch.inference_mode():
        for batch_index, (images, _) in enumerate(loaders["calibration"]):
            prepared(images.to(device))
            if batch_index + 1 >= calibration_batches:
                break

    quantized_model = convert_fx(prepared)
    print("Calibration and conversion complete.")

    quantized_model.eval()
    print("\nINT8 CPU benchmark:")

    for batch_size in (1, 16):
        inputs = torch.randn(batch_size, 3, 224, 224)

        with torch.inference_mode():
            for _ in range(10):
                quantized_model(inputs)

            timings = []
            for _ in range(50):
                start = time.perf_counter()
                quantized_model(inputs)
                timings.append(time.perf_counter() - start)

        mean_ms = 1000 * sum(timings) / len(timings)
        print(
            f"Batch {batch_size}: {mean_ms:.2f} ms/batch; "
            f"{mean_ms / batch_size:.2f} ms/image"
        )

    output_path = Path("checkpoints/resnet18_ptq_int8_state.pt")
    torch.save(
        {
            "model_state_dict": quantized_model.state_dict(),
            "class_names": checkpoint["class_names"],
            "backend": engine,
            "calibration_batches": calibration_batches,
        },
        output_path,
    )
    print(f"Quantized state saved: {output_path}")

    for split in ("validation", "plantdoc"):
        metrics = evaluate_model(
            model=quantized_model,
            loader=loaders[split],
            num_classes=len(checkpoint["class_names"]),
            device=device,
        )
        print(f"\n{split} metrics:")
        for key, value in metrics.items():
            print(f"{key}: {value}")


if __name__ == "__main__":
    main()

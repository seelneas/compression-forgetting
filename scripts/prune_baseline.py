from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.nn.utils.prune as prune

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.compress.models import build_model


def main():
    device = torch.device("cpu")

    source_path = Path("checkpoints/resnet18_baseline_epoch1.pt")
    checkpoint = torch.load(
        source_path,
        map_location=device,
        weights_only=False,
    )

    sparsity_levels = [0.30, 0.50, 0.70, 0.90]

    for amount in sparsity_levels:
        model = build_model(
            num_classes=len(checkpoint["class_names"]),
            pretrained=False,
        )
        model.load_state_dict(checkpoint["model_state_dict"])

        eligible = [
            (module, "weight")
            for module in model.modules()
            if isinstance(module, (nn.Conv2d, nn.Linear))
        ]

        prune.global_unstructured(
            eligible,
            pruning_method=prune.L1Unstructured,
            amount=amount,
        )

        for module, name in eligible:
            prune.remove(module, name)

        total = sum(
            module.weight.numel()
            for module, _ in eligible
        )

        zero_count = sum(
            torch.count_nonzero(module.weight == 0).item()
            for module, _ in eligible
        )

        output_path = Path(
            f"checkpoints/resnet18_pruned_{int(amount * 100)}.pt"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": checkpoint["class_names"],
                "pruning": "global_l1_unstructured",
                "amount": amount,
            },
            output_path,
        )

        print(f"\nPruning level: {amount:.0%}")
        print(f"Saved: {output_path}")
        print(f"Eligible weights: {total:,}")
        print(f"Zero weights: {zero_count:,}")
        print(f"Actual sparsity: {zero_count / total:.2%}")


if __name__ == "__main__":
    main()
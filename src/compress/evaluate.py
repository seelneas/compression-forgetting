import torch

from src.compress.metrics import classification_metrics


@torch.no_grad()
def evaluate_model(model, loader, num_classes, device):
    """Evaluate a model over a complete DataLoader."""
    model.eval()
    all_logits = []
    all_targets = []

    for images, targets in loader:
        images = images.to(device)
        logits = model(images)

        all_logits.append(logits.detach().cpu())
        all_targets.append(targets.detach().cpu())

    if not all_logits:
        raise ValueError("Cannot evaluate an empty DataLoader")

    logits = torch.cat(all_logits, dim=0)
    targets = torch.cat(all_targets, dim=0)

    return classification_metrics(
        logits=logits,
        targets=targets,
        num_classes=num_classes,
    )

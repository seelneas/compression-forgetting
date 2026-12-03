import torch
import torch.nn.functional as F


def classification_metrics(logits, targets, num_classes, n_bins=15):
    """
    Calculate classification metrics from model logits and integer labels.

    Returns overall accuracy, macro accuracy over classes present in targets,
    per-class accuracy/counts, negative log-likelihood, and expected
    calibration error (ECE).
    """
    if logits.ndim != 2:
        raise ValueError("logits must have shape [batch, num_classes]")
    if targets.ndim != 1:
        raise ValueError("targets must have shape [batch]")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits and targets must have the same batch size")
    if logits.shape[1] != num_classes:
        raise ValueError("logits class dimension does not match num_classes")
    if targets.numel() == 0:
        raise ValueError("targets cannot be empty")

    targets = targets.to(device=logits.device, dtype=torch.long)
    probabilities = F.softmax(logits, dim=1)
    confidences, predictions = probabilities.max(dim=1)
    correct = predictions.eq(targets)

    per_class_accuracy = {}
    per_class_count = {}

    for class_idx in range(num_classes):
        class_mask = targets.eq(class_idx)
        count = int(class_mask.sum().item())
        per_class_count[class_idx] = count

        if count:
            per_class_accuracy[class_idx] = float(
                correct[class_mask].float().mean().item()
            )
        else:
            per_class_accuracy[class_idx] = None

    present_class_accuracies = [
        value for value in per_class_accuracy.values()
        if value is not None
    ]

    nll = F.cross_entropy(logits, targets).item()

    ece = torch.zeros((), device=logits.device)
    bin_edges = torch.linspace(
        0, 1, n_bins + 1, device=logits.device
    )

    for bin_idx in range(n_bins):
        lower = bin_edges[bin_idx]
        upper = bin_edges[bin_idx + 1]

        if bin_idx == 0:
            in_bin = (confidences >= lower) & (confidences <= upper)
        else:
            in_bin = (confidences > lower) & (confidences <= upper)

        if in_bin.any():
            bin_accuracy = correct[in_bin].float().mean()
            bin_confidence = confidences[in_bin].mean()
            ece += in_bin.float().mean() * torch.abs(
                bin_accuracy - bin_confidence
            )

    return {
        "accuracy": float(correct.float().mean().item()),
        "macro_accuracy": sum(present_class_accuracies)
        / len(present_class_accuracies),
        "per_class_accuracy": per_class_accuracy,
        "per_class_count": per_class_count,
        "nll": float(nll),
        "ece": float(ece.item()),
    }
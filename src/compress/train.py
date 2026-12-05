import torch
import torch.nn.functional as F
import time


def train_one_epoch(model, loader, optimizer, device):
    """Train for one epoch and return sample-weighted loss and accuracy."""
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        logits = model(images)
        loss = F.cross_entropy(logits, targets)

        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_examples += batch_size

    if total_examples == 0:
        raise ValueError("Cannot train on an empty DataLoader")

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "examples": total_examples,
    }
def train_distillation_one_epoch(
    teacher,
    student,
    loader,
    optimizer,
    device,
    temperature=4.0,
    alpha=0.5,
    report_every=10,
):
    """Train a student with teacher predictions and report batch progress."""
    teacher.eval()
    student.train()

    total_loss = 0.0
    total_correct = 0
    total_examples = 0
    total_batches = len(loader)

    start_time = time.time()

    for batch_index, (images, targets) in enumerate(loader):
        images = images.to(device)
        targets = targets.to(device, dtype=torch.long)

        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_logits = teacher(images)

        student_logits = student(images)

        hard_loss = F.cross_entropy(student_logits, targets)

        soft_loss = F.kl_div(
            F.log_softmax(student_logits / temperature, dim=1),
            F.softmax(teacher_logits / temperature, dim=1),
            reduction="batchmean",
        ) * (temperature ** 2)

        loss = (1.0 - alpha) * hard_loss + alpha * soft_loss

        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (student_logits.argmax(dim=1) == targets).sum().item()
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
                f"running loss: {total_loss / total_examples:.4f}"
            )

    if total_examples == 0:
        raise ValueError("Cannot train on an empty DataLoader")

    return {
        "loss": total_loss / total_examples,
        "accuracy": total_correct / total_examples,
        "examples": total_examples,
    }
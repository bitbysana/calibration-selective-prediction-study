import time
import torch
import random
import numpy as np
import torch.nn.functional as F

from src.data import normalise


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_epoch(model, loader, optimizer, device):
    model.train()
    seen, correct, total_loss = 0, 0, 0.0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(normalise(images))
        loss = F.cross_entropy(logits, labels)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        seen += len(labels)
        total_loss += loss.item() * len(labels)
        correct += (logits.argmax(1) == labels).sum().item()

    return total_loss / seen, correct / seen


def train(
    model,
    loader,
    device,
    epochs,
    lr,
    momentum,
    weight_decay,
    lr_drops,
    on_epoch_end,
    start_epoch=0,
    state=None,
):
    model.to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=lr,
        momentum=momentum,
        weight_decay=weight_decay,
    )
    milestones = [max(1, int(fraction * epochs)) for fraction in lr_drops]
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones, gamma=0.1)

    if state:
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])

    for epoch in range(start_epoch + 1, epochs + 1):
        start = time.time()
        epoch_lr = optimizer.param_groups[0]["lr"]
        loss, accuracy = train_epoch(model, loader, optimizer, device)
        scheduler.step()

        record = {
            "epoch": epoch,
            "lr": epoch_lr,
            "train_loss": loss,
            "train_acc": accuracy,
            "seconds": round(time.time() - start, 1),
        }
        on_epoch_end(
            record,
            {"optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict()},
        )


@torch.inference_mode()
def predict_logits(model, images, device, batch_size=500):
    model.to(device).eval()
    batches = [
        model(normalise(images[start : start + batch_size].to(device))).float().cpu()
        for start in range(0, len(images), batch_size)
    ]

    return torch.cat(batches).numpy()

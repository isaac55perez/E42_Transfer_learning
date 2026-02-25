"""Training loop with early stopping; returns history for plotting."""
import torch
import torch.nn as nn
from tqdm import tqdm

from .config import EARLY_STOP_PATIENCE, LR_FEATURE_EXTRACTION, LR_FINETUNE_HEAD, LR_FINETUNE_BACKBONE, LR_FROM_SCRATCH


def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in tqdm(loader, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, pred = out.max(1)
        total += y.size(0)
        correct += pred.eq(y).sum().item()
    return total_loss / len(loader), correct / total


@torch.no_grad()
def validate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item()
        _, pred = out.max(1)
        total += y.size(0)
        correct += pred.eq(y).sum().item()
    return total_loss / len(loader), correct / total


def train(
    model,
    train_loader,
    val_loader,
    max_epochs,
    device,
    mode="feature_extraction",
    checkpoint_path=None,
    patience=EARLY_STOP_PATIENCE,
):
    criterion = nn.CrossEntropyLoss()
    if mode == "feature_extraction":
        params = [p for p in model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(params, lr=LR_FEATURE_EXTRACTION)
    elif mode == "from_scratch":
        params = model.parameters()
        optimizer = torch.optim.Adam(params, lr=LR_FROM_SCRATCH)
    else:
        head_params = list(model.fc.parameters())
        backbone_params = list(model.layer4.parameters())
        params = [
            {"params": head_params, "lr": LR_FINETUNE_HEAD},
            {"params": backbone_params, "lr": LR_FINETUNE_BACKBONE},
        ]
        optimizer = torch.optim.Adam(params)

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        tl, ta = train_epoch(model, train_loader, criterion, optimizer, device)
        vl, va = validate(model, val_loader, criterion, device)
        history["train_loss"].append(tl)
        history["train_acc"].append(ta)
        history["val_loss"].append(vl)
        history["val_acc"].append(va)
        print(f"Epoch {epoch+1}/{max_epochs}  train_loss={tl:.4f} train_acc={ta:.4f}  val_loss={vl:.4f} val_acc={va:.4f}")

        if vl < best_val_loss:
            best_val_loss = vl
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if checkpoint_path and best_state and epochs_no_improve == 0:
            torch.save({"epoch": epoch, "model_state_dict": best_state, "val_loss": vl, "val_acc": va}, checkpoint_path)

        if epochs_no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return history

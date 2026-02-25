"""Run transfer learning: Approach 1 — Feature extraction (freeze base, train only fc)."""
import sys
from pathlib import Path

import torch

# Add project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import ensure_dirs, OUTPUT_DIR, CHECKPOINT_DIR, MAX_EPOCHS
from src.data import get_dataloaders
from src.model import get_model
from src.train import train
from src.plots import save_plots


def main():
    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = get_dataloaders()
    model = get_model(mode="feature_extraction")
    model = model.to(device)

    checkpoint_path = CHECKPOINT_DIR / "feature_extraction_best.pt"
    history = train(
        model,
        train_loader,
        val_loader,
        max_epochs=MAX_EPOCHS,
        device=device,
        mode="feature_extraction",
        checkpoint_path=checkpoint_path,
    )

    save_plots(history, OUTPUT_DIR, prefix="feature_extraction")
    print(f"Plots saved to {OUTPUT_DIR}")
    if history["val_acc"]:
        print(f"Best val acc: {max(history['val_acc']):.4f}")
        print(f"Best val loss: {min(history['val_loss']):.4f}")


if __name__ == "__main__":
    main()

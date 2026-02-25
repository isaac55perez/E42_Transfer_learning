"""Run transfer learning: Approach 2 — Fine-tuning (unfreeze layer4 and fc). Optionally resume from feature-extraction checkpoint."""
import argparse
import sys
from pathlib import Path

import torch

# Add project root for imports
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import ensure_dirs, OUTPUT_DIR, CHECKPOINT_DIR, MAX_EPOCHS
from src.data import get_dataloaders
from src.model import get_model, load_checkpoint
from src.train import train
from src.plots import save_plots


def main():
    parser = argparse.ArgumentParser(description="Fine-tune ResNet on Imagenette.")
    parser.add_argument(
        "--resume-from-fe",
        action="store_true",
        help="Load feature_extraction_best.pt then fine-tune (resume transfer learning from FE checkpoint).",
    )
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_loader, val_loader = get_dataloaders()
    model = get_model(mode="fine_tuning")
    if args.resume_from_fe:
        fe_path = CHECKPOINT_DIR / "feature_extraction_best.pt"
        if fe_path.exists():
            load_checkpoint(model, fe_path, device=device)
            model = model.to(device)
            print(f"Resumed from {fe_path}")
        else:
            print(f"Warning: {fe_path} not found, fine-tuning from ImageNet init.")
            model = model.to(device)
    else:
        model = model.to(device)

    checkpoint_path = CHECKPOINT_DIR / "fine_tuning_best.pt"
    history = train(
        model,
        train_loader,
        val_loader,
        max_epochs=MAX_EPOCHS,
        device=device,
        mode="fine_tuning",
        checkpoint_path=checkpoint_path,
    )

    save_plots(history, OUTPUT_DIR, prefix="fine_tuning")
    print(f"Plots saved to {OUTPUT_DIR}")
    if history["val_acc"]:
        print(f"Best val acc: {max(history['val_acc']):.4f}")
        print(f"Best val loss: {min(history['val_loss']):.4f}")


if __name__ == "__main__":
    main()

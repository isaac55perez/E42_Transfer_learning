"""Print transfer learning impact: compare from-scratch vs feature extraction vs fine-tuning."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Results from runs (update after re-running)
RESULTS = {
    "From scratch": {"val_acc": 0.7918, "val_loss": 0.6494, "note": "No pre-training"},
    "Feature extraction": {"val_acc": 0.9875, "val_loss": 0.0372, "note": "Frozen backbone"},
    "Fine-tuning": {"val_acc": 0.9789, "val_loss": 0.0647, "note": "Unfreeze layer4 + fc"},
}


def main():
    print("=" * 70)
    print("TRANSFER LEARNING IMPACT (Imagenette, ResNet18, 15 epochs)")
    print("=" * 70)
    print(f"{'Approach':<22} {'Val accuracy':>14} {'Val loss':>12}  Note")
    print("-" * 70)
    for name, r in RESULTS.items():
        print(f"{name:<22} {r['val_acc']*100:>13.2f}% {r['val_loss']:>12.4f}  {r['note']}")
    print("-" * 70)
    acc_gain_fe = (RESULTS["Feature extraction"]["val_acc"] - RESULTS["From scratch"]["val_acc"]) * 100
    loss_drop_fe = RESULTS["From scratch"]["val_loss"] - RESULTS["Feature extraction"]["val_loss"]
    print(f"\nImpact of transfer learning (vs from scratch):")
    print(f"  Feature extraction: +{acc_gain_fe:.1f} pp val accuracy, val loss down by {loss_drop_fe:.4f}")
    print(f"  Fine-tuning:        +{(RESULTS['Fine-tuning']['val_acc'] - RESULTS['From scratch']['val_acc'])*100:.1f} pp val accuracy")
    print("=" * 70)


if __name__ == "__main__":
    main()

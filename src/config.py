"""Central config: paths, hyperparameters, early stopping."""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"

# Dataset
NUM_CLASSES = 10  # Imagenette
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_SIZE = 224

# Training
BATCH_SIZE = 32
NUM_WORKERS = 4
MAX_EPOCHS = 15
EARLY_STOP_PATIENCE = 3

# Learning rates
LR_FEATURE_EXTRACTION = 0.001
LR_FINETUNE_HEAD = 0.001
LR_FINETUNE_BACKBONE = 0.0001
LR_FROM_SCRATCH = 0.001

# Model
RESNET_VARIANT = "resnet18"  # or resnet34, resnet50

def ensure_dirs():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

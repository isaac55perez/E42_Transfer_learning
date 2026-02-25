# ResNet Transfer Learning Example (PyTorch)

Two transfer learning approaches on **Imagenette**: (1) **Feature extraction** (freeze base, train only the new classifier), (2) **Fine-tuning** (unfreeze last block + classifier, two learning rates).

## Dataset

**Imagenette** — 10 classes, train/val splits, no manual annotation. Downloaded automatically on first run via `torchvision.datasets.Imagenette`. Classes: tench, English springer, cassette player, chainsaw, church, French horn, garbage truck, gas pump, golf ball, parachute.

To use another dataset (e.g. Oxford-IIIT Pet), change the dataset constructor in `src/data.py` and set `NUM_CLASSES` in `src/config.py`.

## Setup (uv and venv)

1. **Create a virtual environment with uv**
   ```bash
   uv venv
   ```
   This creates a `.venv` directory in the project root.

2. **Activate the virtual environment**
   - Linux/macOS: `source .venv/bin/activate`
   - Windows: `.venv\Scripts\activate`

3. **Install dependencies with uv**
   ```bash
   uv pip install -r requirements.txt
   ```
   Alternatively, without activating: `uv run pip install -r requirements.txt` then run scripts with `uv run python run_feature_extraction.py`.

## Requirements

- Python 3.8+
- `torch`, `torchvision`, `matplotlib`, `tqdm` (see `requirements.txt`)

## How to run

**Feature extraction (freeze base, train only fc)**  
```bash
python run_feature_extraction.py
```

**Fine-tuning (unfreeze layer4 + fc, two learning rates)**  
```bash
python run_fine_tuning.py
```

**Fine-tuning starting from feature-extraction checkpoint (resume transfer learning)**  
Run feature extraction first, then fine-tune from that checkpoint:
```bash
python run_feature_extraction.py
python run_fine_tuning.py --resume-from-fe
```

**From-scratch baseline (no pre-trained weights)**  
To measure transfer learning impact, train the same architecture without ImageNet weights:
```bash
python run_from_scratch.py
```

Outputs:

- **Plots**: `outputs/feature_extraction_*.png`, `outputs/fine_tuning_*.png`, `outputs/from_scratch_*.png` (loss and accuracy curves).
- **Checkpoints**: `outputs/checkpoints/feature_extraction_best.pt`, `outputs/checkpoints/fine_tuning_best.pt`, `outputs/checkpoints/from_scratch_best.pt`.

## Transfer learning impact

To **resume or demonstrate the effect of transfer learning**:

1. **Compare with training from scratch**  
   Run `python run_from_scratch.py` (same data, same epochs). The same ResNet is trained with **random initialization** (no ImageNet weights). You can then compare:
   - **From scratch**: typically lower val accuracy and slower convergence.
   - **Feature extraction**: pre-trained backbone + new head → much higher accuracy with fewer effective parameters.
   - **Fine-tuning**: pre-trained backbone + unfrozen top layers → often similar or better than FE, depending on data and LR.

2. **Resume fine-tuning from feature extraction**  
   After `run_feature_extraction.py`, run `run_fine_tuning.py --resume-from-fe`. This loads the best feature-extraction checkpoint and then fine-tunes `layer4` and `fc`. You get a two-stage transfer: first train only the head on frozen features, then adapt the top of the backbone. Compare metrics/plots with fine-tuning from ImageNet init (no `--resume-from-fe`).

3. **Summary table** (from actual runs)
   | Approach            | Best val acc | Best val loss | Note                    |
   |---------------------|-------------|---------------|-------------------------|
   | From scratch        | **79.18%**  | 0.6494        | No pre-training         |
   | Feature extraction  | **98.75%**  | **0.0372**    | Frozen backbone         |
   | Fine-tuning         | 97.89%      | 0.0647        | Or use `--resume-from-fe` |

   **Impact**: Transfer learning (feature extraction) adds **+19.6 percentage points** validation accuracy over training from scratch and reduces val loss from 0.65 to 0.04. Fine-tuning is close to feature extraction on this dataset.

   To print this comparison in the terminal: `python show_impact.py`

## Configuration

Edit `src/config.py` for:

- `DATA_ROOT`, `OUTPUT_DIR`, `CHECKPOINT_DIR`
- `BATCH_SIZE`, `MAX_EPOCHS`, `EARLY_STOP_PATIENCE`
- Learning rates: `LR_FEATURE_EXTRACTION`, `LR_FINETUNE_HEAD`, `LR_FINETUNE_BACKBONE`, `LR_FROM_SCRATCH`
- `RESNET_VARIANT`: `resnet18`, `resnet34`, or `resnet50`

## Results

Summary from full runs (Imagenette 320px, ResNet18, 15 max epochs, early stopping patience 3):

| Approach           | Best val accuracy | Best val loss | Epochs (or early stop)     |
|--------------------|--------------------|---------------|----------------------------|
| **From scratch**   | 79.18%             | 0.6494        | 15                         |
| Feature extraction | **98.75%**         | **0.0372**    | 15 (no early stop)         |
| Fine-tuning        | 97.89%             | 0.0647        | 7 (early stop triggered)   |

**Transfer learning impact**: Using ImageNet pre-training (feature extraction) instead of training from scratch improves validation accuracy by **about 20 percentage points** (79% → 99%) and cuts validation loss by an order of magnitude (0.65 → 0.04). Imagenette is an ImageNet subset, so the frozen ResNet backbone already provides strong features; training only the new classifier (fc) was sufficient and avoided overfitting.
- **Fine-tuning**: Unfreezing `layer4` + fc with two learning rates (0.001 head, 0.0001 backbone) led to early stopping after 7 epochs when validation loss did not improve for 3 consecutive epochs. Val loss was a bit higher than in feature extraction, which can happen when the extra capacity starts to overfit or the learning-rate schedule could be tuned further.
- **Overfitting**: In feature extraction, val loss improved through the run (no clear overfitting). In fine-tuning, val loss increased after epoch 4 (best at epoch 4), so early stopping correctly restored the best checkpoint.
- **Learning rates used**: Feature extraction: 0.001 for fc only. Fine-tuning: 0.001 for fc, 0.0001 for layer4.

Plots are saved under `outputs/`: `feature_extraction_*`, `fine_tuning_*`, and `from_scratch_*` (curves, loss, accuracy). If the project path is symlinked, plots may appear under the resolved path (e.g. `outputs/` next to the real project root).

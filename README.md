# PFC Infection: 3D Deep Learning Pipeline

Research code for classifying infection from CT volumes and masks using a 3D ResNet-18 with attention-based MIL pooling. Dataset files and run outputs are intentionally excluded from this repository.

## Setup

1. Create an environment and install `requirements.txt`.
2. Put CT volumes under `data/IMAGE`, masks under `data/LABEL`, and the culture-label workbook at `data/culture_labels.xlsx`, or edit the paths in `config/dl_config.yaml`.
3. Run commands from this repository root.

```bash
python scripts/00_inventory.py --config config/dl_config.yaml
python scripts/01_pilot.py --config config/dl_config.yaml \
  --inventory results/inventory_<date>/00_labels_joined.csv
```

Review the pilot output before training. Phase 2 reserves a locked test set and runs five-fold CV; pass a distinct `--run-name` to preserve previous outputs. To resume the controlled fixed-crop experiment, use its matching config and saved split manifest.

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/02_train_cv.py \
  --config config/dl_config_early_block_freeze_2026-12-12.yaml \
  --inventory results/inventory_<date>/00_labels_joined.csv \
  --run-name train_<date>_early_block_freeze \
  --split-manifest results/split_manifest_clean_<date>.csv \
  --exclude-previous-test-manifest results/split_manifest.csv \
  --resume
```

The early-block-freeze config fixes `conv1`, `bn1`, `layer1`, and `layer2`; later ResNet blocks, attention pooling, and the classifier remain trainable. Config paths are examples and should be adapted to the local data layout.

Phase 3 runs the label-permutation null using the same training-CV split (never the locked test):

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/03_permutation_test.py \
  --config config/dl_config_early_block_freeze_2026-12-12.yaml \
  --inventory results/inventory_<date>/00_labels_joined.csv \
  --split-manifest results/split_manifest_clean_<date>.csv \
  --observed-auc <mean-five-fold-AUC>
```

Phase 4 is a single evaluation of the selected final model on the locked test set. Do not use its results to tune the model or rerun evaluation on that same set.

```bash
python scripts/04_evaluate_locked_test.py \
  --config config/dl_config_early_block_freeze_2026-12-12.yaml \
  --split-manifest results/split_manifest_clean_<date>.csv \
  --checkpoint results/<run-name>/final_model.pt \
  --oof-predictions results/<run-name>/oof_predictions.csv
```

`results/`, checkpoints, local data, and Python cache files are ignored by Git.

## Radiomics

The CT feature extraction, culture and gas-label audit, and model comparison workflows are documented in [radiomics/README.md](radiomics/README.md).

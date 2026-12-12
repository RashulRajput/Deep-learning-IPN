"""
Phase 3: label-permutation null on the cross-validation procedure (not the
locked test set). Runs the same 5-fold CV with shuffled training labels,
repeated n_shuffles times, and reports where the real CV AUC falls in the
null distribution. Checkpoints progress every 20 shuffles so a disconnect
doesn't lose completed work.

Usage:
    python 03_permutation_test.py --config ../config/dl_config.yaml \
        --inventory <path to 00_labels_joined.csv> \
        --observed-auc <float from cv_fold_results.csv mean>
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    load_config, set_global_seed, setup_logging, log_environment,
    resolve_num_workers, resolve_training_device, wrap_model_for_gpus,
)
from dataset import PFCDataset  # noqa: E402
from model import AttentionCultureNet  # noqa: E402
from train_cv_helpers import rows_from_df, train_epoch, evaluate_epoch  # noqa: E402


def one_shuffle_cv_auc(trainval_df, cfg, device, gpu_ids, seed, num_workers):
    rng = np.random.RandomState(seed)
    shuffled_y = rng.permutation(trainval_df.y.values)
    df = trainval_df.copy()
    df["y"] = shuffled_y

    skf = StratifiedKFold(n_splits=cfg["cross_validation"]["n_folds"], shuffle=True,
                           random_state=cfg["seed"])
    fold_aucs = []
    pin = device.type == "cuda"
    for tr_idx, va_idx in skf.split(df, df.y):
        tr_rows = rows_from_df(df.iloc[tr_idx])
        va_rows = rows_from_df(df.iloc[va_idx])
        base_net = AttentionCultureNet(cfg).to(device)
        opt = torch.optim.AdamW(
            base_net.param_groups(cfg), weight_decay=cfg["training"]["weight_decay"]
        )
        net = wrap_model_for_gpus(base_net, gpu_ids)
        loss_fn = torch.nn.BCEWithLogitsLoss()
        train_ds = PFCDataset(tr_rows, cfg, train=False, seed=seed)
        val_ds = PFCDataset(va_rows, cfg, train=False, seed=seed)
        bs = cfg["training"]["batch_size"] or 4
        train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                                   num_workers=num_workers, pin_memory=pin,
                                   persistent_workers=num_workers > 0)
        val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                                 num_workers=num_workers, pin_memory=pin,
                                 persistent_workers=num_workers > 0)
        # Shorter budget per permutation fold — this is a null check, not a
        # fully-tuned model; cap epochs to keep 50+ shuffles tractable.
        best_auc = -1.0
        patience = 0
        max_perm_epochs = min(40, cfg["training"]["max_epochs"])
        for epoch in range(max_perm_epochs):
            train_epoch(
                net, train_loader, opt, loss_fn, device,
                augmentation_cfg=cfg["augmentation"],
                gradient_accumulation_steps=cfg["training"].get(
                    "gradient_accumulation_steps", 1
                ),
            )
            _, val_auc = evaluate_epoch(net, val_loader, loss_fn, device)
            if val_auc > best_auc:
                best_auc, patience = val_auc, 0
            else:
                patience += 1
                if patience >= 10:
                    break
        fold_aucs.append(best_auc)
    return float(np.mean(fold_aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--observed-auc", type=float, required=True,
                     help="Real CV mean AUC from cv_fold_results.csv, to compare against the null.")
    ap.add_argument("--split-manifest", required=True,
                     help="split_manifest.csv from 02_train_cv.py — only the train_cv rows are used.")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["output_root"]) / f"permutation_{date.today().isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(out_dir / "permutation.log"))
    log_environment(logger)
    device, gpu_ids = resolve_training_device(cfg, logger)
    num_workers = resolve_num_workers(cfg, logger)

    manifest = pd.read_csv(args.split_manifest)
    trainval_df = manifest[manifest.split == "train_cv"].copy()
    trainval_df["y"] = trainval_df["y"].astype(int)

    n_shuffles = cfg["permutation_test"]["n_shuffles"]
    results_path = out_dir / "null_aucs.json"
    null_aucs = []
    if results_path.exists():
        with open(results_path) as f:
            null_aucs = json.load(f)
        logger.info("Resuming: %d shuffles already completed.", len(null_aucs))

    for i in range(len(null_aucs), n_shuffles):
        auc = one_shuffle_cv_auc(
            trainval_df, cfg, device, gpu_ids, seed=10_000 + i, num_workers=num_workers
        )
        null_aucs.append(auc)
        logger.info("Shuffle %d/%d: null CV AUC = %.3f", i + 1, n_shuffles, auc)
        if (i + 1) % 20 == 0 or (i + 1) == n_shuffles:
            with open(results_path, "w") as f:
                json.dump(null_aucs, f)
            logger.info("Checkpointed %d shuffles to %s", len(null_aucs), results_path)

    null_arr = np.array(null_aucs)
    p_value = (1 + (null_arr >= args.observed_auc).sum()) / (1 + len(null_arr))
    summary = {
        "observed_cv_auc": args.observed_auc,
        "n_shuffles_completed": len(null_arr),
        "null_mean": float(null_arr.mean()),
        "null_sd": float(null_arr.std()),
        "null_2.5pct": float(np.percentile(null_arr, 2.5)),
        "null_97.5pct": float(np.percentile(null_arr, 97.5)),
        "permutation_p_value": float(p_value),
    }
    with open(out_dir / "permutation_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Permutation test complete: %s", summary)


if __name__ == "__main__":
    main()

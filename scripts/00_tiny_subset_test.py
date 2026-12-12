"""
Tiny Subset Diagnostic Test
===========================
Runs a quick sanity check on a tiny subset of data (10-15 cases) with all
"resistance" factors disabled:
- No augmentation
- No weight decay
- No early stopping
- More epochs (50+)
- Gradient norm logging enabled

This isolates the question: can the code/architecture drive loss down at all
on CT volumes, given everything that could resist it is turned off?

Usage:
    python 00_tiny_subset_test.py --config ../config/dl_config.yaml \
        --inventory <path to 00_labels_joined.csv> \
        --n_cases 15 --max_epochs 50
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (
    load_config, set_global_seed, setup_logging, log_environment,
    resolve_num_workers, resolve_training_device, wrap_model_for_gpus,
)
from dataset import PFCDataset
from model import AttentionCultureNet
from train_cv_helpers import rows_from_df, train_epoch, evaluate_epoch


def main():
    ap = argparse.ArgumentParser(description="Tiny subset diagnostic test")
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument("--n_cases", type=int, default=15, help="Number of cases to use (default: 15)")
    ap.add_argument("--max_epochs", type=int, default=50, help="Max epochs (default: 50)")
    ap.add_argument("--output_dir", type=str, default=None, help="Output directory (default: DL/results/tiny_test_<date>)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg["seed"])

    # Override config for diagnostic run
    cfg["training"]["disable_augmentation"] = True
    cfg["training"]["disable_weight_decay"] = True
    cfg["training"]["disable_early_stopping"] = True
    cfg["training"]["max_epochs"] = args.max_epochs

    out_dir = Path(args.output_dir) if args.output_dir else (
        Path(cfg["paths"]["output_root"]) / f"tiny_test_{date.today().isoformat()}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(out_dir / "tiny_test.log"))
    log_environment(logger)
    device, gpu_ids = resolve_training_device(cfg, logger)
    logger.info("Device: %s", device)
    num_workers = resolve_num_workers(cfg, logger)
    bs = cfg["training"]["batch_size"] or 4
    logger.info("Training batch_size: %d", bs)
    logger.info("=== TINY SUBSET DIAGNOSTIC TEST ===")
    logger.info("Config overrides: disable_augmentation=True, disable_weight_decay=True, disable_early_stopping=True")
    logger.info("Max epochs: %d, n_cases: %d", args.max_epochs, args.n_cases)

    # Load data
    joined = pd.read_csv(args.inventory).dropna(subset=["y", "image_path", "mask_path"]).copy()
    excl = set(cfg["paths"].get("known_exclusions") or [])
    if excl:
        n_before = len(joined)
        joined = joined[~joined.case_id.isin(excl)]
        logger.info("Excluded %d known_exclusions cases.", n_before - len(joined))
    if "mask_empty" in joined.columns:
        empty_cases = joined[joined.mask_empty.astype(bool)]["case_id"].tolist()
        if empty_cases:
            logger.warning("Excluding %d additional empty-mask cases: %s", len(empty_cases), empty_cases)
            joined = joined[~joined.mask_empty.astype(bool)]
    if "geometry_ok" in joined.columns:
        bad_geom = joined[~joined.geometry_ok.astype(bool)]["case_id"].tolist()
        if bad_geom:
            logger.warning("Excluding %d geometry-mismatch cases: %s", len(bad_geom), bad_geom)
            joined = joined[joined.geometry_ok.astype(bool)]
    joined["y"] = joined["y"].astype(int)
    logger.info("Cases available: %d (infection=%d, sterile=%d)",
                 len(joined), (joined.y == 1).sum(), (joined.y == 0).sum())

    # Sample tiny subset, stratified
    n_cases = min(args.n_cases, len(joined))
    tiny_df, _ = train_test_split(
        joined, train_size=n_cases, stratify=joined.y, random_state=cfg["seed"]
    )
    logger.info("Tiny subset: %d cases (infection=%d, sterile=%d)",
                len(tiny_df), (tiny_df.y == 1).sum(), (tiny_df.y == 0).sum())

    # Split into train/val
    train_df, val_df = train_test_split(
        tiny_df, test_size=0.2, stratify=tiny_df.y, random_state=cfg["seed"]
    )
    logger.info("Train: %d, Val: %d", len(train_df), len(val_df))

    train_rows = rows_from_df(train_df)
    val_rows = rows_from_df(val_df)

    train_ds = PFCDataset(train_rows, cfg, train=False, seed=cfg["seed"])
    val_ds = PFCDataset(val_rows, cfg, train=False, seed=cfg["seed"])
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                               num_workers=num_workers, pin_memory=pin,
                               persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                             num_workers=num_workers, pin_memory=pin,
                             persistent_workers=num_workers > 0)

    base_net = AttentionCultureNet(cfg).to(device)
    weight_decay = 0.0  # Force zero for this test
    opt = torch.optim.AdamW(base_net.param_groups(cfg), weight_decay=weight_decay)
    net = wrap_model_for_gpus(base_net, gpu_ids)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    history = []
    for epoch in range(args.max_epochs):
        tr_loss = train_epoch(
            net, train_loader, opt, loss_fn, device,
            augmentation_cfg=cfg["augmentation"],  # will be ignored due to disable_augmentation
        )
        _, tr_auc = evaluate_epoch(net, train_loader, loss_fn, device)
        val_loss, val_auc = evaluate_epoch(net, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_auc": tr_auc,
                         "val_loss": val_loss, "val_auc": val_auc})
        logger.info("epoch %3d | train loss %.4f auc %.3f | val loss %.4f auc %.3f",
                     epoch, tr_loss, tr_auc, val_loss, val_auc)

        # Gradient norm logging every epoch for tiny test
        try:
            backbone = base_net.backbone
            first_conv = None
            last_block = None
            if hasattr(backbone, 'resnet'):
                first_conv = backbone.resnet.conv1
                if hasattr(backbone.resnet, 'layer4') and len(backbone.resnet.layer4) > 0:
                    last_block = backbone.resnet.layer4[-1]
            else:
                first_conv = backbone.stem[0]
                if hasattr(backbone, 'blocks') and len(backbone.blocks) > 0:
                    last_block = backbone.blocks[-1]

            if first_conv is not None and first_conv.weight.grad is not None:
                grad_norm_first = first_conv.weight.grad.norm().item()
                logger.info("  grad_norm first_conv: %.6f", grad_norm_first)
            if last_block is not None:
                last_params = [p for p in last_block.parameters() if p.grad is not None]
                if last_params:
                    grad_norm_last = torch.stack([p.grad.norm() for p in last_params]).norm().item()
                    logger.info("  grad_norm last_block: %.6f", grad_norm_last)
        except Exception as e:
            logger.debug("Gradient norm logging failed: %s", e)

    # Save results
    history_df = pd.DataFrame(history)
    history_df.to_csv(out_dir / "tiny_test_history.csv", index=False)
    logger.info("Saved history to %s", out_dir / "tiny_test_history.csv")

    # Check if loss decreased
    initial_loss = history[0]["train_loss"]
    final_loss = history[-1]["train_loss"]
    loss_decreased = final_loss < initial_loss
    logger.info("=== SUMMARY ===")
    logger.info("Initial train loss: %.4f", initial_loss)
    logger.info("Final train loss: %.4f", final_loss)
    logger.info("Loss decreased: %s", loss_decreased)
    logger.info("Final train AUC: %.3f", history[-1]["train_auc"])
    logger.info("Final val AUC: %.3f", history[-1]["val_auc"])

    if loss_decreased:
        logger.info("SUCCESS: Loss decreased on tiny subset. Pipeline has capacity to learn.")
    else:
        logger.info("FAILURE: Loss did not decrease. Check architecture, data, or initialization.")

    summary = {
        "n_cases": n_cases,
        "max_epochs": args.max_epochs,
        "initial_train_loss": initial_loss,
        "final_train_loss": final_loss,
        "loss_decreased": loss_decreased,
        "final_train_auc": float(history[-1]["train_auc"]),
        "final_val_auc": float(history[-1]["val_auc"]),
        "config_overrides": {
            "disable_augmentation": True,
            "disable_weight_decay": True,
            "disable_early_stopping": True,
        }
    }
    with open(out_dir / "tiny_test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    return 0 if loss_decreased else 1


if __name__ == "__main__":
    sys.exit(main())
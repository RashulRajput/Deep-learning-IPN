"""
Phase 2: reserve a locked test set, run 5-fold stratified CV on the remaining
80% (for a cross-validated performance estimate and early-stopping
reference), then train one final model on the full 80% with an internal
validation split used only for early stopping.

Usage:
    python 02_train_cv.py --config ../config/dl_config.yaml \
        --inventory <path to 00_labels_joined.csv>
"""
import argparse
import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import (  # noqa: E402
    load_config, set_global_seed, setup_logging, log_environment,
    resolve_num_workers, resolve_training_device, wrap_model_for_gpus,
)
from dataset import PFCDataset  # noqa: E402
from model import AttentionCultureNet  # noqa: E402
from train_cv_helpers import rows_from_df, train_epoch, evaluate_epoch  # noqa: E402


def save_checkpoint(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temp_path)
    os.replace(temp_path, path)


def train_one_model(
    train_rows, val_rows, cfg, device, gpu_ids, logger, ckpt_path,
    latest_ckpt_path, num_workers, resume=False,
):
    train_ds = PFCDataset(train_rows, cfg, train=False, seed=cfg["seed"])
    val_ds = PFCDataset(val_rows, cfg, train=False, seed=cfg["seed"])
    bs = cfg["training"]["batch_size"] or 4
    pin = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True,
                               num_workers=num_workers, pin_memory=pin,
                               persistent_workers=num_workers > 0)
    val_loader = DataLoader(val_ds, batch_size=bs, shuffle=False,
                             num_workers=num_workers, pin_memory=pin,
                             persistent_workers=num_workers > 0)

    base_net = AttentionCultureNet(cfg).to(device)
    # Allow disabling weight decay for diagnostic runs
    weight_decay = cfg["training"].get("weight_decay", 1e-4)
    if cfg["training"].get("disable_weight_decay", False):
        weight_decay = 0.0
        logger.info("Weight decay disabled for this run.")
    logger.info("Training weight_decay: %.6g", weight_decay)
    opt = torch.optim.AdamW(
        base_net.param_groups(cfg), weight_decay=weight_decay
    )
    net = wrap_model_for_gpus(base_net, gpu_ids)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    # Allow disabling early stopping for diagnostic runs
    early_stopping_patience = cfg["training"].get("early_stopping_patience", 20)
    if cfg["training"].get("disable_early_stopping", False):
        early_stopping_patience = float('inf')
        logger.info("Early stopping disabled for this run.")
    logger.info("Early stopping patience: %s", early_stopping_patience)

    best_auc, best_epoch, patience_counter = -1.0, -1, 0
    history = []
    start_epoch = 0
    if resume and latest_ckpt_path.is_file():
        checkpoint = torch.load(latest_ckpt_path, map_location=device)
        base_net.load_state_dict(checkpoint["model_state"])
        opt.load_state_dict(checkpoint["optimizer_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_auc = float(checkpoint["best_auc"])
        best_epoch = int(checkpoint["best_epoch"])
        patience_counter = int(checkpoint["patience_counter"])
        history = checkpoint["history"]
        logger.info(
            "Resuming from epoch %d checkpoint %s (best AUC %.3f, epoch %d).",
            start_epoch, latest_ckpt_path, best_auc, best_epoch,
        )
    elif resume and ckpt_path.is_file():
        checkpoint = torch.load(ckpt_path, map_location=device)
        if "model_state" not in checkpoint or "epoch" not in checkpoint or "val_auc" not in checkpoint:
            raise ValueError(f"Cannot warm-start from incomplete best checkpoint: {ckpt_path}")
        base_net.load_state_dict(checkpoint["model_state"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_auc = float(checkpoint["val_auc"])
        best_epoch = int(checkpoint["epoch"])
        history = [{
            "epoch": best_epoch,
            "train_loss": float("nan"),
            "train_auc": float("nan"),
            "val_loss": float("nan"),
            "val_auc": best_auc,
        }]
        logger.warning(
            "Warm-starting from best model checkpoint %s at epoch %d; "
            "optimizer state is unavailable and has been reset.",
            ckpt_path, best_epoch,
        )
        save_checkpoint(
            {
                "model_state": base_net.state_dict(),
                "optimizer_state": opt.state_dict(),
                "epoch": best_epoch,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "patience_counter": 0,
                "history": history,
            },
            latest_ckpt_path,
        )
    elif resume:
        logger.info("No per-epoch checkpoint found at %s; starting from epoch 0.",
                    latest_ckpt_path)

    for epoch in range(start_epoch, cfg["training"]["max_epochs"]):
        # Disable on-device augmentation if config flag is set
        aug_cfg = None if cfg["training"].get("disable_augmentation", False) else cfg["augmentation"]
        tr_loss = train_epoch(
            net, train_loader, opt, loss_fn, device,
            augmentation_cfg=aug_cfg,
            gradient_accumulation_steps=cfg["training"].get(
                "gradient_accumulation_steps", 1
            ),
        )
        _, tr_auc = evaluate_epoch(net, train_loader, loss_fn, device)
        val_loss, val_auc = evaluate_epoch(net, val_loader, loss_fn, device)
        history.append({"epoch": epoch, "train_loss": tr_loss, "train_auc": tr_auc,
                         "val_loss": val_loss, "val_auc": val_auc})
        logger.info("epoch %3d | train loss %.4f auc %.3f | val loss %.4f auc %.3f",
                     epoch, tr_loss, tr_auc, val_loss, val_auc)

        # Log gradient norms for diagnostic purposes (first conv and last block)
        if epoch < 5 or epoch % 10 == 0:
            try:
                backbone = base_net.backbone
                # Get first conv layer (works for both MONAI and manual backbones)
                first_conv = None
                last_block = None
                if hasattr(backbone, 'resnet'):
                    # MONAI backbone
                    first_conv = backbone.resnet.conv1
                    # Last block is layer4's last BasicBlock
                    if hasattr(backbone.resnet, 'layer4') and len(backbone.resnet.layer4) > 0:
                        last_block = backbone.resnet.layer4[-1]
                else:
                    # Manual backbone
                    first_conv = backbone.stem[0]
                    if hasattr(backbone, 'blocks') and len(backbone.blocks) > 0:
                        last_block = backbone.blocks[-1]

                if first_conv is not None and first_conv.weight.grad is not None:
                    grad_norm_first = first_conv.weight.grad.norm().item()
                    logger.info("  grad_norm first_conv: %.6f", grad_norm_first)
                if last_block is not None:
                    # Get grad norm of the last block's parameters
                    last_params = [p for p in last_block.parameters() if p.grad is not None]
                    if last_params:
                        grad_norm_last = torch.stack([p.grad.norm() for p in last_params]).norm().item()
                        logger.info("  grad_norm last_block: %.6f", grad_norm_last)
            except Exception as e:
                logger.debug("Gradient norm logging failed: %s", e)

        if val_auc > best_auc:
            best_auc, best_epoch, patience_counter = val_auc, epoch, 0
            save_checkpoint(
                {"model_state": base_net.state_dict(), "epoch": epoch, "val_auc": val_auc},
                ckpt_path,
            )
        else:
            patience_counter += 1
        save_checkpoint(
            {
                "model_state": base_net.state_dict(),
                "optimizer_state": opt.state_dict(),
                "epoch": epoch,
                "best_auc": best_auc,
                "best_epoch": best_epoch,
                "patience_counter": patience_counter,
                "history": history,
            },
            latest_ckpt_path,
        )
        if patience_counter >= early_stopping_patience:
            logger.info("Early stopping at epoch %d (best epoch %d, val_auc %.3f)",
                        epoch, best_epoch, best_auc)
            break
    return history, best_auc, best_epoch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", required=True)
    ap.add_argument(
        "--resume",
        action="store_true",
        help="Reuse the saved split and skip folds with both checkpoint and history files",
    )
    ap.add_argument(
        "--run-name",
        help="Use a distinct output directory under output_root instead of train_<date>",
    )
    ap.add_argument(
        "--split-manifest",
        help="Path to read/write the split manifest (default: output_root/split_manifest.csv)",
    )
    ap.add_argument(
        "--exclude-previous-test-manifest",
        help="Exclude prior locked-test case IDs before creating a new split",
    )
    ap.add_argument("--mask-coverage-audit", help="Train-CV-only crop coverage CSV")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg["seed"])
    run_name = args.run_name or f"train_{date.today().isoformat()}"
    if Path(run_name).name != run_name or run_name in {".", ".."}:
        raise ValueError("--run-name must be a single directory name")
    out_dir = Path(cfg["paths"]["output_root"]) / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(out_dir / "train.log"))
    log_environment(logger)
    device, gpu_ids = resolve_training_device(cfg, logger)
    logger.info("Device: %s", device)
    num_workers = resolve_num_workers(cfg, logger)
    bs = cfg["training"]["batch_size"] or 4
    accumulation_steps = cfg["training"].get("gradient_accumulation_steps", 1)
    logger.info("Training batch_size: %d (gradient accumulation: %d, effective batch size: %d)",
                bs, accumulation_steps, bs * accumulation_steps)
    fixed_crop_mm = cfg["preprocessing"].get("fixed_crop_size_mm")
    if fixed_crop_mm is not None:
        crop_vox_xyz = [int(round(mm / spacing)) for mm, spacing in
                        zip(fixed_crop_mm, cfg["preprocessing"]["resample_spacing_mm"])]
        logger.info(
            "Preprocessing fixed crop: %s mm XYZ at %s mm spacing; tensor shape %s ZYX; resizing disabled.",
            fixed_crop_mm, cfg["preprocessing"]["resample_spacing_mm"],
            tuple(reversed(crop_vox_xyz)),
        )
    logger.info(
        "Regularization config: dropout=%.2f weight_decay=%.6g patience=%s freeze_backbone=%s freeze_early_blocks=%s",
        cfg["model"].get("dropout", 0.0), cfg["training"].get("weight_decay", 1e-4),
        cfg["training"].get("early_stopping_patience", 20),
        cfg["model"].get("freeze_backbone", False),
        cfg["model"].get("freeze_early_blocks", False),
    )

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

    if args.exclude_previous_test_manifest:
        prior_path = Path(args.exclude_previous_test_manifest)
        if not prior_path.is_file():
            raise FileNotFoundError(f"Prior split manifest not found: {prior_path}")
        prior = pd.read_csv(prior_path)
        if not {"case_id", "split"}.issubset(prior.columns):
            raise ValueError(f"Prior split manifest is missing required columns: {prior_path}")
        prior_test_ids = set(prior.loc[prior["split"] == "locked_test", "case_id"])
        if not prior_test_ids:
            raise ValueError(f"Prior split manifest has no locked_test cases: {prior_path}")
        missing_ids = prior_test_ids - set(joined["case_id"])
        if missing_ids:
            raise ValueError(
                f"{len(missing_ids)} prior locked-test cases are missing from the current inventory"
            )
        joined = joined[~joined["case_id"].isin(prior_test_ids)].copy()
        logger.info("Excluded %d previously evaluated locked-test cases.", len(prior_test_ids))
        logger.warning(
            "The new locked test will come from cases used in the previous CV; "
            "it is not an independent external test set."
        )

    logger.info("Cases available for modeling: %d (infection=%d, sterile=%d)",
                 len(joined), (joined.y == 1).sum(), (joined.y == 0).sum())

    split_path = (
        Path(args.split_manifest) if args.split_manifest
        else Path(cfg["paths"]["output_root"]) / "split_manifest.csv"
    )
    if (
        args.exclude_previous_test_manifest
        and Path(args.exclude_previous_test_manifest).resolve() == split_path.resolve()
    ):
        raise ValueError(
            "The new split manifest must not overwrite the previous locked-test manifest"
        )
    logger.warning(
        "Splits are case_id-level; patient-level separation cannot be guaranteed "
        "without a patient identifier."
    )
    if args.resume:
        if not split_path.is_file():
            raise FileNotFoundError(f"Cannot resume without split manifest: {split_path}")
        manifest = pd.read_csv(split_path)
        if not {"case_id", "y", "split"}.issubset(manifest.columns):
            raise ValueError(f"Split manifest is missing required columns: {split_path}")
        if manifest["case_id"].duplicated().any():
            raise ValueError(f"Split manifest contains duplicate case IDs: {split_path}")
        current_labels = joined.set_index("case_id")["y"].sort_index()
        saved_labels = manifest.set_index("case_id")["y"].astype(int).sort_index()
        if not current_labels.equals(saved_labels):
            raise ValueError(
                "Current inventory cases or labels differ from the saved split manifest"
            )
        trainval_df = manifest[manifest.split == "train_cv"].copy()
        test_df = manifest[manifest.split == "locked_test"].copy()
        if len(trainval_df) + len(test_df) != len(manifest):
            raise ValueError(f"Split manifest has unknown split values: {split_path}")
        logger.info("Resuming with existing split manifest: %s", split_path)
    else:
        # --- Reserve the locked test set BEFORE any model development ---
        trainval_df, test_df = train_test_split(
            joined, test_size=cfg["cross_validation"]["test_set_fraction"],
            stratify=joined.y, random_state=cfg["seed"]
        )
        manifest = pd.concat([
            trainval_df.assign(split="train_cv"),
            test_df.assign(split="locked_test"),
        ])
        split_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(split_path, index=False)

    coverage_summary = None
    if args.mask_coverage_audit:
        audit = pd.read_csv(args.mask_coverage_audit)
        required = {"case_id", "label", "mask_coverage_fraction"}
        if not required.issubset(audit.columns):
            raise ValueError(f"Coverage audit is missing columns: {sorted(required - set(audit.columns))}")
        if audit["case_id"].duplicated().any():
            raise ValueError("Coverage audit contains duplicate case IDs")
        cv_labels = trainval_df[["case_id", "y"]].merge(
            audit[["case_id", "label", "mask_coverage_fraction"]],
            on="case_id", how="left", validate="one_to_one",
        )
        if cv_labels["mask_coverage_fraction"].isna().any():
            missing = cv_labels.loc[cv_labels.mask_coverage_fraction.isna(), "case_id"].tolist()
            raise ValueError(f"Coverage audit is missing train_cv cases: {missing}")
        if not (cv_labels["y"].astype(int) == cv_labels["label"].astype(int)).all():
            raise ValueError("Coverage audit labels do not match split manifest")
        cv_labels[["case_id", "y", "mask_coverage_fraction"]].to_csv(
            out_dir / "mask_coverage.csv", index=False
        )
        values = cv_labels["mask_coverage_fraction"].astype(float)
        coverage_summary = {"min": float(values.min()), "median": float(values.median()),
                            "below_90": int((values < 0.90).sum()), "n": int(len(values))}
        logger.info("Train-CV mask coverage: n=%d min=%.4f median=%.4f cases_below_90pct=%d",
                    coverage_summary["n"], coverage_summary["min"],
                    coverage_summary["median"], coverage_summary["below_90"])
    logger.info("Locked test set reserved: %d cases (infection=%d, sterile=%d). "
                "Train/CV set: %d cases. Manifest: %s",
                len(test_df), (test_df.y == 1).sum(), (test_df.y == 0).sum(),
                len(trainval_df), split_path)
    logger.warning("Do NOT evaluate on locked_test again until the single Phase 4 run.")

    # --- Phase 2 step 2: cross-validation on the 80% ---
    skf = StratifiedKFold(n_splits=cfg["cross_validation"]["n_folds"], shuffle=True,
                           random_state=cfg["seed"])
    fold_results = []
    oof_records = []
    for fold, (tr_idx, va_idx) in enumerate(skf.split(trainval_df, trainval_df.y)):
        fold_number = fold + 1
        logger.info("=== Fold %d/%d ===", fold_number, cfg["cross_validation"]["n_folds"])
        tr_rows = rows_from_df(trainval_df.iloc[tr_idx])
        va_rows = rows_from_df(trainval_df.iloc[va_idx])
        ckpt_path = out_dir / f"fold{fold}_best.pt"
        latest_ckpt_path = out_dir / f"fold{fold}_latest.pt"
        history_path = out_dir / f"fold{fold}_history.csv"
        if args.resume and ckpt_path.is_file() and history_path.is_file():
            history_df = pd.read_csv(history_path)
            if history_df.empty or "val_auc" not in history_df:
                raise ValueError(f"Cannot resume from invalid fold history: {history_path}")
            best_row = history_df.loc[history_df["val_auc"].idxmax()]
            best_auc = float(best_row["val_auc"])
            best_epoch = int(best_row["epoch"])
            logger.info("Resume: reusing completed fold %d (best AUC %.3f, epoch %d).",
                        fold_number, best_auc, best_epoch)
        else:
            if args.resume and latest_ckpt_path.exists():
                logger.info(
                    "Resume: continuing fold %d from its latest epoch checkpoint.",
                    fold_number,
                )
            elif args.resume and ckpt_path.exists():
                logger.info(
                    "Resume: fold %d has a best checkpoint but no per-epoch "
                    "checkpoint; warm-starting with a fresh optimizer.",
                    fold_number,
                )
            set_global_seed(cfg["seed"] + fold)
            history, best_auc, best_epoch = train_one_model(
                tr_rows, va_rows, cfg, device, gpu_ids, logger, ckpt_path,
                latest_ckpt_path, num_workers=num_workers, resume=args.resume,
            )
            pd.DataFrame(history).to_csv(history_path, index=False)
        fold_results.append({"fold": fold, "best_val_auc": best_auc, "best_epoch": best_epoch,
                              "n_train": len(tr_rows), "n_val": len(va_rows)})
        logger.info(
            "Fold %d best val AUC: %.3f (epoch %d)",
            fold_number, best_auc, best_epoch,
        )

        # Collect OOF predictions from best checkpoint for threshold selection in Phase 4
        net = AttentionCultureNet(cfg).to(device)
        net.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
        net.eval()
        va_loader = DataLoader(PFCDataset(va_rows, cfg, train=False, seed=cfg["seed"]),
                               batch_size=bs, shuffle=False, num_workers=num_workers)
        with torch.no_grad():
            for volumes, labels, case_ids, _, _ in va_loader:
                logits, _ = net(volumes.to(device))
                probs = torch.sigmoid(logits).cpu().numpy()
                for cid, lbl, prob in zip(case_ids, labels.numpy(), probs):
                    oof_records.append({"case_id": cid, "label": int(lbl), "predicted_prob": float(prob), "fold": fold})

    oof_df = pd.DataFrame(oof_records)
    oof_path = out_dir / "oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    logger.info("Saved %d out-of-fold predictions to %s", len(oof_df), oof_path)

    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(out_dir / "cv_fold_results.csv", index=False)
    logger.info("CV mean AUC: %.3f (SD %.3f) across %d folds",
                 fold_df.best_val_auc.mean(), fold_df.best_val_auc.std(), len(fold_df))

    # --- Phase 2 step 3: final model on the full 80%, internal split for early stopping only ---
    final_train_df, final_val_df = train_test_split(
        trainval_df, test_size=0.15, stratify=trainval_df.y, random_state=cfg["seed"]
    )
    final_ckpt_path = out_dir / "final_model.pt"
    final_latest_ckpt_path = out_dir / "final_model_latest.pt"
    set_global_seed(cfg["seed"] + cfg["cross_validation"]["n_folds"])
    history, best_auc, best_epoch = train_one_model(
        rows_from_df(final_train_df), rows_from_df(final_val_df), cfg, device, gpu_ids,
        logger, final_ckpt_path, final_latest_ckpt_path,
        num_workers=num_workers, resume=args.resume,
    )
    pd.DataFrame(history).to_csv(out_dir / "final_model_history.csv", index=False)
    best_epoch_metrics = next(row for row in history if row["epoch"] == best_epoch)
    logger.info("Final model trained. Best internal val AUC %.3f (epoch %d). Checkpoint: %s",
                 best_auc, best_epoch, final_ckpt_path)

    # Save attention maps for 2 infection + 2 sterile internal-val examples
    ex_pos = final_val_df[final_val_df.y == 1].head(2)
    ex_neg = final_val_df[final_val_df.y == 0].head(2)
    ex_rows = rows_from_df(pd.concat([ex_pos, ex_neg]))
    if ex_rows:
        net = AttentionCultureNet(cfg).to(device)
        net.load_state_dict(torch.load(final_ckpt_path, map_location=device)["model_state"])
        net.eval()
        ex_loader = DataLoader(PFCDataset(ex_rows, cfg, train=False, seed=cfg["seed"]),
                               batch_size=len(ex_rows), shuffle=False, num_workers=0)
        attn_examples = {}
        with torch.no_grad():
            for volumes, labels, case_ids, _, _ in ex_loader:
                logits, attn = net(volumes.to(device))
                probs = torch.sigmoid(logits).cpu().numpy()
                for cid, lbl, prob, a in zip(case_ids, labels.numpy(), probs, attn.cpu().numpy()):
                    attn_examples[cid] = {
                        "label": int(lbl),
                        "predicted_prob": float(prob),
                        "attention_weights": a.tolist(),
                    }
        with open(out_dir / "attention_weights_examples.json", "w") as f:
            json.dump(attn_examples, f, indent=2)
        logger.info("Saved attention map examples for %d cases.", len(attn_examples))

    summary = {
        "cv_mean_auc": float(fold_df.best_val_auc.mean()),
        "cv_sd_auc": float(fold_df.best_val_auc.std()),
        "n_folds": len(fold_df),
        "fixed_crop_size_mm_xyz": cfg["preprocessing"].get("fixed_crop_size_mm"),
        "train_cv_mask_coverage_min": coverage_summary["min"] if coverage_summary else None,
        "train_cv_mask_coverage_below_90_n": coverage_summary["below_90"] if coverage_summary else None,
        "final_model_best_epoch": best_epoch,
        "final_model_train_auc": float(best_epoch_metrics["train_auc"]),
        "final_model_internal_val_auc": float(best_auc),
        "final_model_auc_method": "best checkpoint evaluated on unaugmented splits",
        "batch_size": bs,
        "gpu_ids": gpu_ids,
        "num_workers": num_workers,
        "oof_predictions": str(oof_path),
        "final_model_checkpoint": str(final_ckpt_path),
        "split_manifest": str(split_path),
        "locked_test_n": len(test_df),
    }
    with open(out_dir / "train_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("Phase 2 complete. Summary: %s", summary)


if __name__ == "__main__":
    main()

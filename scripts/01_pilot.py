"""
Phase 1: pilot run on 10 cases (mixed infection/sterile) — crop, augment,
one training step on GPU, checkpoint save/load. Stops and writes a failure
report if anything breaks, rather than continuing silently.

Usage:
    python 01_pilot.py --config ../config/dl_config.yaml --inventory <path to 00_labels_joined.csv>
"""
import argparse
import sys
import traceback
from datetime import date
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, set_global_seed, setup_logging, log_environment, resolve_num_workers  # noqa: E402
from dataset import PFCDataset  # noqa: E402
from model import AttentionCultureNet  # noqa: E402


def pick_pilot_rows(joined: pd.DataFrame, cfg: dict, logger, n=10, include_case_ids=()):
    joined = joined.dropna(subset=["y", "image_path", "mask_path"]).copy()
    excl = set(cfg["paths"].get("known_exclusions") or [])
    if excl:
        joined = joined[~joined.case_id.isin(excl)]
    if "mask_empty" in joined.columns:
        joined = joined[~joined.mask_empty.astype(bool)]
    if "geometry_ok" in joined.columns:
        joined = joined[joined.geometry_ok.astype(bool)]
    joined["y"] = joined["y"].astype(int)
    forced = joined[joined.case_id.isin(include_case_ids)]
    missing = set(include_case_ids) - set(forced.case_id)
    if missing:
        raise ValueError(f"Requested pilot IDs missing from eligible inventory: {sorted(missing)}")
    rest = joined[~joined.case_id.isin(forced.case_id)]
    n_rest = max(0, n - len(forced))
    n_pos = max(0, n // 2 - int((forced.y == 1).sum()))
    pos = rest[rest.y == 1].head(n_pos)
    neg = rest[rest.y == 0].head(max(0, n_rest - len(pos)))
    rows = pd.concat([forced, pos, neg]).drop_duplicates("case_id").head(n)
    logger.info("Picked %d pilot cases (pos=%d, neg=%d)", len(rows), len(pos), len(neg))
    return [
        {"case_id": r.case_id, "image_path": r.image_path, "mask_path": r.mask_path, "label": r.y}
        for r in rows.itertuples()
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inventory", required=True,
                    help="Path to 00_labels_joined.csv from the inventory step.")
    ap.add_argument("--run-name", required=True, help="Unique pilot output directory name")
    ap.add_argument("--include-case-ids", nargs="*", default=[], help="Train-CV case IDs to include in the first pilot batch")
    ap.add_argument("--mask-coverage-audit", help="Train-CV-only crop coverage CSV")
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["output_root"]) / args.run_name
    out_dir.mkdir(parents=True, exist_ok=False)
    logger = setup_logging(str(out_dir / "pilot.log"))
    log_environment(logger)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)
    num_workers = resolve_num_workers(cfg, logger)

    try:
        joined = pd.read_csv(args.inventory)
        rows = pick_pilot_rows(joined, cfg, logger, n=10, include_case_ids=args.include_case_ids)
        logger.info("Pilot cases: %s", [r["case_id"] for r in rows])

        if args.mask_coverage_audit:
            audit = pd.read_csv(args.mask_coverage_audit).set_index("case_id")
            for row in rows:
                if row["case_id"] in audit.index:
                    logger.info("Pilot crop coverage %s: %.4f", row["case_id"], float(audit.loc[row["case_id"], "mask_coverage_fraction"]))
        logger.info("Effective fixed crop mm XYZ: %s", cfg["preprocessing"].get("fixed_crop_size_mm"))
        logger.info("Regularization: dropout=%.3f weight_decay=%.6g patience=%s",
                    cfg["model"].get("dropout", 0), cfg["training"].get("weight_decay", 1e-4),
                    cfg["training"].get("early_stopping_patience", 20))
        ds = PFCDataset(rows, cfg, train=True, seed=cfg["seed"])
        bs = min(cfg["training"]["batch_size"] or 4, len(rows))
        logger.info("Pilot batch_size: %d", bs)
        loader = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=num_workers)

        batch = next(iter(loader))
        volumes, labels, case_ids, exceeded, coverage = batch
        logger.info("Batch volume shape: %s | labels: %s | exceeded-crop-box: %s | coverage: %s",
                     tuple(volumes.shape), labels.tolist(), exceeded.tolist(), coverage.tolist())
        assert not torch.isnan(volumes).any(), "NaN values in cropped/augmented volumes"
        assert volumes.shape[1] == cfg["model"]["input_channels"]

        net = AttentionCultureNet(cfg).to(device)
        opt = torch.optim.AdamW(net.param_groups(cfg), weight_decay=cfg["training"]["weight_decay"])
        loss_fn = torch.nn.BCEWithLogitsLoss()

        net.train()
        volumes, labels = volumes.to(device), labels.to(device)
        logits, attn = net(volumes)
        loss = loss_fn(logits, labels)
        loss.backward()

        # Gradient norm check on first step (Point 4 from diagnostics)
        try:
            backbone = net.backbone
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
            logger.warning("Gradient norm logging failed: %s", e)

        opt.step()
        opt.zero_grad()
        logger.info("One training step OK. Loss=%.4f | attn weights shape=%s | "
                    "backbone=%s | pretrained_loaded=%s",
                    loss.item(), tuple(attn.shape), net.backbone_kind, net.pretrained_loaded)

        ckpt_path = out_dir / "pilot_checkpoint.pt"
        torch.save({"model_state": net.state_dict(), "opt_state": opt.state_dict()}, ckpt_path)
        reloaded = AttentionCultureNet(cfg).to(device)
        reloaded.load_state_dict(torch.load(ckpt_path, map_location=device)["model_state"])
        logger.info("Checkpoint save/load OK: %s", ckpt_path)

        logger.info("PILOT PASSED. Review config fixed settings (crop size, HU window, "
                    "backbone/pretrained status) before the full run. See %s", out_dir)

    except Exception:  # noqa: BLE001
        fail_path = out_dir / "pilot_failure.md"
        with open(fail_path, "w") as f:
            f.write("# Pilot failure\n\n```\n")
            f.write(traceback.format_exc())
            f.write("\n```\n")
        logger.error("PILOT FAILED. Wrote %s. STOPPING.", fail_path)
        sys.exit(1)


if __name__ == "__main__":
    main()

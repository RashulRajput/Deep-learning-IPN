"""
Phase 4: ONE evaluation of the final trained model on the locked test set.
Also derives a decision threshold from training-only out-of-fold predictions
(never from the test set), and saves attention maps for a few example cases.

Run this exactly once. Do not retrain or adjust settings based on its output.

Usage:
    python 04_evaluate_locked_test.py --config ../config/dl_config.yaml \
        --split-manifest <path to split_manifest.csv> \
        --checkpoint <path to final_model.pt> \
        --oof-predictions <path to a CSV with case_id,label,predicted_prob
                            from the training folds, used only to set the threshold>
"""
import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score, confusion_matrix
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, set_global_seed, setup_logging, log_environment, resolve_num_workers  # noqa: E402
from dataset import PFCDataset  # noqa: E402
from model import AttentionCultureNet  # noqa: E402
from train_cv_helpers import rows_from_df  # noqa: E402


def bootstrap_auc_ci(y_true, y_score, n_boot, ci, seed):
    rng = np.random.RandomState(seed)
    boots = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        if len(set(y_true[idx])) < 2:
            continue
        boots.append(roc_auc_score(y_true[idx], y_score[idx]))
    lo, hi = np.percentile(boots, ci)
    return float(lo), float(hi), len(boots)


def pick_threshold_from_oof(oof_path):
    if not oof_path:
        return 0.5, "default (no OOF predictions supplied)"
    oof = pd.read_csv(oof_path)
    # Youden's J on training out-of-fold predictions only.
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(oof.label, oof.predicted_prob)
    j = tpr - fpr
    best = thr[np.argmax(j)]
    return float(best), f"Youden's J on {len(oof)} training out-of-fold predictions"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split-manifest", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--oof-predictions", default=None)
    ap.add_argument("--n-attention-examples", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(args.config)
    set_global_seed(cfg["seed"])
    out_dir = Path(cfg["paths"]["output_root"]) / f"locked_test_eval_{date.today().isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(out_dir / "eval.log"))
    log_environment(logger)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_workers = resolve_num_workers(cfg, logger)

    manifest = pd.read_csv(args.split_manifest)
    test_df = manifest[manifest.split == "locked_test"].copy()
    test_df["y"] = test_df["y"].astype(int)
    logger.info("Locked test set: %d cases (infection=%d, sterile=%d)",
                len(test_df), (test_df.y == 1).sum(), (test_df.y == 0).sum())
    logger.warning("This script evaluates the locked test set. Run it ONCE. "
                    "Do not retrain and re-run after seeing the result.")

    net = AttentionCultureNet(cfg).to(device)
    state = torch.load(args.checkpoint, map_location=device)
    net.load_state_dict(state["model_state"])
    net.eval()

    rows = rows_from_df(test_df)
    ds = PFCDataset(rows, cfg, train=False, seed=cfg["seed"])
    bs = cfg["training"]["batch_size"] or 4
    loader = DataLoader(ds, batch_size=bs, shuffle=False,
                         num_workers=num_workers, pin_memory=(device.type == "cuda"))

    all_probs, all_labels, all_ids, attn_store = [], [], [], {}
    with torch.no_grad():
        for batch in loader:
            volumes, labels, case_ids, exceeded = batch[:4]
            volumes = volumes.to(device)
            logits, attn = net(volumes)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.extend(probs.tolist())
            all_labels.extend(labels.numpy().tolist())
            all_ids.extend(case_ids)
            for cid, a in zip(case_ids, attn.cpu().numpy()):
                attn_store[cid] = a.tolist()

    y_true = np.array(all_labels).astype(int)
    y_score = np.array(all_probs)

    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)
    lo, hi, n_boot_used = bootstrap_auc_ci(
        y_true, y_score, cfg["evaluation"]["bootstrap_resamples"],
        cfg["evaluation"]["bootstrap_ci"], seed=cfg["seed"]
    )

    threshold, threshold_source = pick_threshold_from_oof(args.oof_predictions)
    preds = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) else float("nan")
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    bal_acc = balanced_accuracy_score(y_true, preds)

    results_df = pd.DataFrame({"case_id": all_ids, "actual_culture": y_true,
                                "predicted_probability_infection": y_score,
                                "predicted_class": preds})
    results_df.to_csv(out_dir / "locked_test_predictions.csv", index=False)

    with open(out_dir / "attention_weights_examples.json", "w") as f:
        example_ids = list(attn_store.keys())[: args.n_attention_examples]
        json.dump({cid: attn_store[cid] for cid in example_ids}, f, indent=2)

    summary = {
        "n_test": len(y_true), "prevalence": float(y_true.mean()),
        "test_auc": float(auc), "bootstrap_ci": [lo, hi], "bootstrap_resamples_used": n_boot_used,
        "average_precision": float(ap),
        "threshold": threshold, "threshold_source": threshold_source,
        "balanced_accuracy": float(bal_acc), "sensitivity": float(sens), "specificity": float(spec),
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }
    with open(out_dir / "locked_test_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    logger.info("LOCKED TEST RESULT (final, single evaluation): %s", summary)
    logger.info("Predictions saved to %s", out_dir / "locked_test_predictions.csv")


if __name__ == "__main__":
    main()

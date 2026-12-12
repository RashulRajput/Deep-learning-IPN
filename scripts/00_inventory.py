"""
Phase 0: locate image/mask pairs, auto-detect the pairing pattern, check
geometry, and join to labels. Read-only. Stops and writes a failure report
if pairing is ambiguous rather than guessing.

Usage:
    python 00_inventory.py --config ../config/dl_config.yaml
"""
import argparse
import concurrent.futures
import os
import re
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, setup_logging, log_environment  # noqa: E402

NIFTI_EXTS = (".nii.gz", ".nii")


def list_nifti(folder: Path):
    out = {}
    for ext in NIFTI_EXTS:
        for p in folder.glob(f"*{ext}"):
            stem = p.name
            for e in NIFTI_EXTS:
                if stem.endswith(e):
                    stem = stem[: -len(e)]
                    break
            out[stem] = p
    return out


def try_identical(images: dict, masks: dict):
    common = set(images) & set(masks)
    return {k: (images[k], masks[k]) for k in common}, len(common) / max(len(images), 1)


def try_suffix(images: dict, masks: dict, suffixes=("_mask", "_label", "_seg", "_Mask", "_Label")):
    best_pairs, best_rate, best_suffix = {}, 0.0, None
    for suf in suffixes:
        pairs = {}
        for img_stem, img_path in images.items():
            candidate = img_stem + suf
            if candidate in masks:
                pairs[img_stem] = (img_path, masks[candidate])
        rate = len(pairs) / max(len(images), 1)
        if rate > best_rate:
            best_pairs, best_rate, best_suffix = pairs, rate, suf
    return best_pairs, best_rate, best_suffix


def try_prefix(images: dict, masks: dict):
    """Match by a shared leading case-ID token, e.g. IPN_PGI_0001 in both names,
    even if the rest of the filename differs."""
    def extract_id(stem):
        m = re.match(r"^([A-Za-z]+[_-][A-Za-z]+[_-]?\d{3,5}|[A-Za-z0-9]+[-_]\d{3,5})", stem)
        return m.group(1) if m else None

    img_by_id, mask_by_id = {}, {}
    for stem, p in images.items():
        cid = extract_id(stem)
        if cid:
            img_by_id.setdefault(cid, p)
    for stem, p in masks.items():
        cid = extract_id(stem)
        if cid:
            mask_by_id.setdefault(cid, p)
    common = set(img_by_id) & set(mask_by_id)
    pairs = {cid: (img_by_id[cid], mask_by_id[cid]) for cid in common}
    rate = len(pairs) / max(len(images), 1)
    return pairs, rate


def check_geometry(img_path: Path, mask_path: Path):
    img = sitk.ReadImage(str(img_path))
    msk = sitk.ReadImage(str(mask_path))
    size_match = img.GetSize() == msk.GetSize()
    spacing_match = np.allclose(img.GetSpacing(), msk.GetSpacing(), atol=1e-3)
    origin_match = np.allclose(img.GetOrigin(), msk.GetOrigin(), atol=1e-2)
    arr = sitk.GetArrayFromImage(msk)
    voxel_count = int((arr > 0).sum())
    spacing = msk.GetSpacing()
    volume_ml = voxel_count * np.prod(spacing) / 1000.0
    return {
        "geometry_ok": bool(size_match and spacing_match and origin_match),
        "mask_voxel_count": voxel_count,
        "mask_volume_ml": round(float(volume_ml), 2),
        "mask_empty": voxel_count == 0,
    }


def _check_geometry_worker(item):
    case_id, img_path, mask_path = item
    geo = check_geometry(img_path, mask_path)
    return {"case_id": case_id, "image_path": str(img_path), "mask_path": str(mask_path), **geo}


def load_labels(cfg):
    lp = cfg["paths"]
    if lp.get("labels_xlsx"):
        df = pd.read_excel(lp["labels_xlsx"])
    elif lp.get("labels_csv"):
        df = pd.read_csv(lp["labels_csv"])
    else:
        return None
    cols_lower = {c.strip().lower(): c for c in df.columns}
    code_col = cols_lower.get("code") or cols_lower.get("case_id")
    if code_col is None:
        raise ValueError(f"Could not find CODE/case_id column in labels file. Columns: {list(df.columns)}")
    y_col = cols_lower.get("culture")
    if y_col is None:
        for c in df.columns:
            if c.strip().lower().startswith("culture"):
                y_col = c
                break
    if y_col is None:
        raise ValueError(f"Could not find Culture column in labels file. Columns: {list(df.columns)}")
    out = df[[code_col, y_col]].copy()
    out.columns = ["CODE", "y"]
    out["CODE"] = out["CODE"].astype(str).str.strip()
    return out.dropna(subset=["CODE", "y"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["output_root"]) / f"inventory_{date.today().isoformat()}"
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(str(out_dir / "inventory.log"))
    log_environment(logger)

    image_dir = Path(cfg["paths"]["image_dir"])
    mask_dir = Path(cfg["paths"]["mask_dir"])
    logger.info("Scanning %s and %s", image_dir, mask_dir)

    images = list_nifti(image_dir)
    masks = list_nifti(mask_dir)
    logger.info("Found %d image files, %d mask files", len(images), len(masks))

    candidates = []
    pairs_a, rate_a = try_identical(images, masks)
    candidates.append(("identical_filename", pairs_a, rate_a, None))
    pairs_b, rate_b, suf = try_suffix(images, masks)
    candidates.append(("suffix_pattern", pairs_b, rate_b, suf))
    pairs_c, rate_c = try_prefix(images, masks)
    candidates.append(("shared_id_prefix", pairs_c, rate_c, None))

    candidates.sort(key=lambda x: x[2], reverse=True)
    best_name, best_pairs, best_rate, best_detail = candidates[0]
    logger.info("Best pairing pattern: %s (match rate %.1f%%, detail=%s)",
                best_name, best_rate * 100, best_detail)
    for name, _, rate, detail in candidates:
        logger.info("  tried %-18s rate=%.1f%% detail=%s", name, rate * 100, detail)

    if best_rate < 0.95:
        fail_path = out_dir / "00_pairing_failure.md"
        with open(fail_path, "w") as f:
            f.write("# Pairing failure\n\n")
            f.write(f"Best pattern `{best_name}` only matched {best_rate*100:.1f}% of image files "
                    f"(threshold is 95%).\n\n## Patterns tried\n\n")
            for name, p, rate, detail in candidates:
                f.write(f"- {name}: {rate*100:.1f}% matched, detail={detail}\n")
            unmatched_images = set(images) - set(
                k if best_name != "shared_id_prefix" else None for k in best_pairs
            )
            f.write(f"\n## Unmatched image files (first 50)\n\n")
            unmatched = sorted(set(images) - set(best_pairs.keys()))[:50]
            for u in unmatched:
                f.write(f"- {u}\n")
        logger.error("Pairing ambiguous — wrote %s. STOPPING. Do not guess a mapping.", fail_path)
        sys.exit(1)

    n_workers = os.cpu_count() or 1
    logger.info("Checking geometry for %d pairs using %d CPU workers...", len(best_pairs), n_workers)
    items = [(case_id, img_path, mask_path) for case_id, (img_path, mask_path) in sorted(best_pairs.items())]
    with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as executor:
        rows = list(executor.map(_check_geometry_worker, items))
    inv = pd.DataFrame(rows)
    inv.to_csv(out_dir / "00_inventory.csv", index=False)
    logger.info("Wrote inventory for %d cases to %s", len(inv), out_dir / "00_inventory.csv")

    n_geom_fail = int((~inv.geometry_ok).sum())
    n_empty = int(inv.mask_empty.sum())
    logger.info("Geometry mismatches: %d | Empty masks: %d", n_geom_fail, n_empty)
    if n_geom_fail:
        logger.warning("Cases with geometry mismatch:\n%s",
                        inv.loc[~inv.geometry_ok, "case_id"].tolist())
    if n_empty:
        logger.warning("Cases with empty mask:\n%s", inv.loc[inv.mask_empty, "case_id"].tolist())

    labels = load_labels(cfg)
    if labels is None:
        logger.warning("No labels file configured (paths.labels_xlsx / labels_csv). "
                        "Set one in dl_config.yaml and re-run to get the label join report.")
    else:
        joined = labels.merge(inv, left_on="CODE", right_on="case_id", how="left")
        n_matched = int(joined.case_id.notna().sum())
        n_unmatched_labeled = int(joined.case_id.isna().sum())
        n_unlabeled_with_images = int((~inv.case_id.isin(labels.CODE)).sum())
        logger.info("Labels matched to images: %d | labeled but no image: %d | "
                    "images with no label: %d", n_matched, n_unmatched_labeled, n_unlabeled_with_images)
        joined.to_csv(out_dir / "00_labels_joined.csv", index=False)

    known_excl = set(cfg["paths"].get("known_exclusions") or [])
    present_excl = known_excl & set(inv.case_id)
    logger.info("Known prior exclusions present in this inventory: %s", sorted(present_excl))

    logger.info("Phase 0 complete. Review %s before proceeding to the pilot.", out_dir)


if __name__ == "__main__":
    main()

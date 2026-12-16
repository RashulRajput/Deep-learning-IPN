"""Step 1: measure gas inside every mask. Does not read culture labels."""
import re, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
import config as C

NAME = re.compile(r"^(IPN_PGI_\d{4})(_mask)?\.nii(\.gz)?$", re.IGNORECASE)

def find_pairs(root):
    images, masks = {}, {}
    for p in sorted(root.rglob("*.nii*")):
        m = NAME.match(p.name)
        if not m:
            continue
        store, cid = (masks if m.group(2) else images), m.group(1).upper()
        if cid in store:
            sys.exit(f"Two files for {cid}: {store[cid]} and {p}. Keep only one.")
        store[cid] = p
    for cid in sorted(set(images) ^ set(masks)):
        print("WARNING: image or mask missing for", cid)
    return {c: (images[c], masks[c]) for c in sorted(set(images) & set(masks))}

def body_region(ct):
    """Per slice: largest tissue object with holes filled. Removes room air and padding."""
    body = np.zeros(ct.shape, bool)
    for z in range(ct.shape[0]):
        lab, n = ndi.label(ct[z] > C.GAS_HU)
        if n:
            sizes = np.bincount(lab.ravel()); sizes[0] = 0
            body[z] = ndi.binary_fill_holes(lab == sizes.argmax())
    return body

def measure(cid, image_path, mask_path):
    img, msk = sitk.ReadImage(str(image_path)), sitk.ReadImage(str(mask_path))
    if img.GetSize() != msk.GetSize() or not all(
            np.allclose(a, b, atol=1e-3) for a, b in [
                (img.GetSpacing(), msk.GetSpacing()), (img.GetOrigin(), msk.GetOrigin()),
                (img.GetDirection(), msk.GetDirection())]):
        raise ValueError("image and mask geometry differ")
    ct = sitk.GetArrayFromImage(img).astype(np.float32)
    labels = sitk.GetArrayFromImage(msk)
    flags = []
    if ct.min() >= 0:
        ct -= C.HU_OFFSET; flags.append("hu_offset_corrected")
    if ct.min() < -3100 or ct.max() > 8000:
        flags.append("extreme_intensity")
    if np.setdiff1d(np.unique(labels), [0, 1]).size:
        flags.append("extra_mask_labels")
    mask = labels == 1
    if not mask.any():
        raise ValueError("mask has no voxels with label 1")

    # crop to the mask (one voxel margin)
    idx = np.nonzero(mask)
    box = tuple(slice(max(i.min() - 1, 0), min(i.max() + 2, s)) for i, s in zip(idx, mask.shape))
    body = body_region(ct[box[0]])[:, box[1], box[2]]
    ct, mask = ct[box], mask[box]
    spacing = img.GetSpacing()[::-1]                       # z, y, x in mm
    voxel = float(np.prod(spacing))

    lab, n = ndi.label(mask & body & (ct < C.GAS_HU), structure=np.ones((3, 3, 3)))
    sizes = np.bincount(lab.ravel(), minlength=n + 1) * voxel
    sizes[0] = 0
    keep = sizes >= C.MIN_BUBBLE_MM3
    gas = keep[lab]
    depth = ndi.distance_transform_edt(np.pad(mask, 1), sampling=spacing)[1:-1, 1:-1, 1:-1]
    interior = depth > C.ERODE_MM
    mask_mm3, gas_mm3 = mask.sum() * voxel, gas.sum() * voxel
    row = {
        "case_id": cid,
        "gas_present": int(gas_mm3 >= C.MIN_GAS_MM3),
        "gas_volume_ml": gas_mm3 / 1000,
        "gas_fraction": gas_mm3 / mask_mm3,
        "gas_bubble_count": int(keep.sum()),
        "gas_largest_bubble_ml": float(sizes[keep].max()) / 1000 if keep.any() else 0.0,
        "gas_interior_volume_ml": (gas & interior).sum() * voxel / 1000,
        "gas_interior_fraction": (gas & interior).sum() / max(interior.sum(), 1),
        "mask_volume_ml": mask_mm3 / 1000,
        "flags": ";".join(flags),
    }
    save_picture(cid, ct, mask, gas, spacing, row)
    return row

def save_picture(cid, ct, mask, gas, spacing, row):
    """Slice with most gas (or most mask), for visual checking."""
    area = gas.sum((1, 2)) if gas.any() else mask.sum((1, 2))
    z = int(area.argmax())
    fig, ax = plt.subplots(1, 2, figsize=(9, 4.5))
    for a in ax:
        a.imshow(ct[z], cmap="gray", vmin=-500, vmax=300, aspect=spacing[1] / spacing[2])
        a.contour(mask[z], [0.5], colors="yellow", linewidths=0.8)
        a.axis("off")
    ax[1].imshow(np.ma.masked_where(~gas[z], gas[z]), cmap="autumn", alpha=0.8,
                 aspect=spacing[1] / spacing[2])
    fig.suptitle(f"{cid}  gas {row['gas_volume_ml']:.2f} mL  {row['flags']}")
    fig.tight_layout(); fig.savefig(C.OUT / "qc_png" / f"{cid}.png", dpi=110); plt.close(fig)

def main():
    (C.OUT / "qc_png").mkdir(parents=True, exist_ok=True)
    pairs = find_pairs(C.DATA_DIR)
    if not pairs:
        sys.exit(f"No IPN_PGI_*.nii.gz image/mask pairs under {C.DATA_DIR}")
    print("Pairs found:", len(pairs))
    rows, errors = [], []
    for i, (cid, (ip, mp)) in enumerate(pairs.items(), 1):
        try:
            rows.append(measure(cid, ip, mp))
            r = rows[-1]
            print(f"[{i}/{len(pairs)}] {cid} gas={r['gas_volume_ml']:.2f} mL {r['flags']}", flush=True)
        except Exception as e:
            errors.append({"case_id": cid, "error": str(e)})
            print(f"[{i}/{len(pairs)}] {cid} FAILED: {e}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(C.OUT / "gas_features.csv", index=False)
    pd.DataFrame(errors, columns=["case_id", "error"]).to_csv(C.OUT / "gas_errors.csv", index=False)
    review = C.OUT / "gas_review.csv"
    if not review.exists():                # never overwrite your decisions
        todo = df[(df.gas_present == 1) | (df["flags"] != "")]
        todo[["case_id", "gas_volume_ml", "gas_interior_volume_ml", "flags"]].assign(
            decision="", comment="").to_csv(review, index=False)
    print(f"\nCases with gas: {int(df.gas_present.sum())} of {len(df)} | failed: {len(errors)}")
    print("Now check the pictures in", C.OUT / "qc_png", "and fill", review)

if __name__ == "__main__":
    main()

"""Audit connected mask components and crop coverage without changing training settings."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy import ndimage
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import resample_to_spacing  # noqa: E402


def audit_mask(mask_path, spacing_mm, crop_margin_mm, min_crop_size_mm):
    mask_image = sitk.ReadImage(mask_path)
    mask_image = resample_to_spacing(
        mask_image, spacing_mm, "nearest", default_pixel_value=0
    )
    mask = sitk.GetArrayFromImage(mask_image) > 0
    voxel_count = int(mask.sum())
    if voxel_count == 0:
        raise ValueError("Mask is empty after resampling")

    labels, component_count = ndimage.label(
        mask, structure=np.ones((3, 3, 3), dtype=np.uint8)
    )
    component_voxels = np.bincount(labels.ravel())[1:]
    order = np.argsort(component_voxels)[::-1]
    spacing_zyx = np.asarray(spacing_mm[::-1], dtype=np.float64)

    centers = np.asarray(
        ndimage.center_of_mass(mask, labels, range(1, component_count + 1)),
        dtype=np.float64,
    )
    largest_pair_distance = 0.0
    if component_count > 1:
        largest_centers = centers[order[:2]]
        largest_pair_distance = float(
            np.linalg.norm((largest_centers[0] - largest_centers[1]) * spacing_zyx)
        )

    coords = np.where(mask)
    bbox_span_mm = (np.asarray([axis.max() - axis.min() + 1 for axis in coords])
                    * spacing_zyx)
    crop_extent_mm = np.maximum(
        bbox_span_mm + 2 * crop_margin_mm,
        np.asarray(min_crop_size_mm[::-1], dtype=np.float64),
    )
    largest_ml = component_voxels[order[0]] * np.prod(spacing_zyx) / 1000.0
    second_ml = (
        component_voxels[order[1]] * np.prod(spacing_zyx) / 1000.0
        if component_count > 1 else 0.0
    )

    return {
        "component_count_26_connected": int(component_count),
        "mask_volume_ml": voxel_count * np.prod(spacing_zyx) / 1000.0,
        "largest_component_ml": largest_ml,
        "second_largest_component_ml": second_ml,
        "largest_two_centroid_distance_mm": largest_pair_distance,
        "mask_bbox_span_z_mm": bbox_span_mm[0],
        "mask_bbox_span_y_mm": bbox_span_mm[1],
        "mask_bbox_span_x_mm": bbox_span_mm[2],
        "crop_extent_z_mm": crop_extent_mm[0],
        "crop_extent_y_mm": crop_extent_mm[1],
        "crop_extent_x_mm": crop_extent_mm[2],
        "crop_exceeds_96mm": bool(np.any(crop_extent_mm > 96.0)),
        "status": "ok",
        "error": "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    with args.config.open() as config_file:
        config = yaml.safe_load(config_file)
    preprocessing = config["preprocessing"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with args.inventory.open(newline="") as inventory_file:
        for case in csv.DictReader(inventory_file):
            row = {
                "case_id": case.get("case_id", case.get("CODE", "")),
                "label": case.get("y", ""),
                "mask_path": case.get("mask_path", ""),
            }
            try:
                row.update(audit_mask(
                    row["mask_path"],
                    preprocessing["resample_spacing_mm"],
                    preprocessing["crop_margin_mm"],
                    preprocessing["min_crop_size_mm"],
                ))
            except (OSError, RuntimeError, ValueError) as error:
                row.update({
                    "component_count_26_connected": "",
                    "mask_volume_ml": "",
                    "largest_component_ml": "",
                    "second_largest_component_ml": "",
                    "largest_two_centroid_distance_mm": "",
                    "mask_bbox_span_z_mm": "",
                    "mask_bbox_span_y_mm": "",
                    "mask_bbox_span_x_mm": "",
                    "crop_extent_z_mm": "",
                    "crop_extent_y_mm": "",
                    "crop_extent_x_mm": "",
                    "crop_exceeds_96mm": "",
                    "status": "error",
                    "error": str(error),
                })
            rows.append(row)

    fieldnames = list(rows[0]) if rows else []
    with args.output.open("w", newline="") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    successful = [row for row in rows if row["status"] == "ok"]
    multiple = sum(row["component_count_26_connected"] > 1 for row in successful)
    oversized = sum(row["crop_exceeds_96mm"] for row in successful)
    errors = len(rows) - len(successful)
    print(
        f"Audited {len(rows)} cases: {len(successful)} successful, {errors} errors; "
        f"{multiple} have multiple 26-connected components; "
        f"{oversized} require a crop extent over 96 mm on at least one axis."
    )
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()

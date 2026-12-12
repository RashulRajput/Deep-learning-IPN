"""Dataset module for fixed-spacing, fixed-physical-field PFC volumes.

Images and masks are resampled to a common spacing, cropped or padded around
the mask center to a fixed physical field of view, normalized, and augmented
only when enabled for training.
"""
import random

import numpy as np
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset


def resample_to_spacing(image: sitk.Image, spacing, interpolator, default_pixel_value):
    original_spacing = image.GetSpacing()
    original_size = image.GetSize()
    new_size = [
        int(round(osz * ospc / nspc))
        for osz, ospc, nspc in zip(original_size, original_spacing, spacing)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(spacing)
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(default_pixel_value))
    resampler.SetInterpolator(
        sitk.sitkLinear if interpolator == "linear" else sitk.sitkNearestNeighbor
    )
    return resampler.Execute(image)


def crop_around_mask_bbox(img_arr: np.ndarray, mask_arr: np.ndarray, spacing_mm,
                          margin_mm: float, min_crop_size_mm, image_pad_value=-1000.0):
    """Crop the full mask bounding box plus physical margin, with a minimum
    physical extent. Arrays and returned crops use (z, y, x) order."""
    coords = np.argwhere(mask_arr > 0)
    if len(coords) == 0:
        raise ValueError("Empty mask encountered in crop_around_mask_bbox")

    spacing_zyx = np.asarray(spacing_mm[::-1], dtype=np.float64)
    margin_vox = np.ceil(margin_mm / spacing_zyx).astype(int)
    min_size_vox = np.ceil(
        np.asarray(min_crop_size_mm[::-1], dtype=np.float64) / spacing_zyx
    ).astype(int)
    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0) + 1
    bbox_size = bbox_max - bbox_min
    crop_size = np.maximum(bbox_size + 2 * margin_vox, min_size_vox)
    center = (bbox_min + bbox_max) / 2.0
    starts = np.floor(center - crop_size / 2.0).astype(int)
    ends = starts + crop_size

    slices = tuple(
        slice(max(start, 0), min(end, dim))
        for start, end, dim in zip(starts, ends, img_arr.shape)
    )
    pads = tuple(
        (max(0, -start), max(0, end - dim))
        for start, end, dim in zip(starts, ends, img_arr.shape)
    )
    exceeded = any(before or after for before, after in pads)

    img_crop = np.pad(
        img_arr[slices], pads, mode="constant", constant_values=image_pad_value
    )
    mask_crop = np.pad(
        mask_arr[slices], pads, mode="constant", constant_values=0
    )
    return img_crop, mask_crop, exceeded


def crop_to_fixed_physical_size(img_arr: np.ndarray, mask_arr: np.ndarray,
                                spacing_mm, fixed_crop_size_mm,
                                image_pad_value=-1000.0):
    """Crop/pad around the mask bbox center to a fixed physical XYZ size.

    Returns image, mask, whether the crop extends beyond the scan, and the
    fraction of the resampled mask retained. Arrays use (z, y, x) order.
    """
    coords = np.argwhere(mask_arr > 0)
    if len(coords) == 0:
        raise ValueError("Empty mask encountered in crop_to_fixed_physical_size")
    spacing_zyx = np.asarray(spacing_mm[::-1], dtype=np.float64)
    crop_size_zyx = np.rint(
        np.asarray(fixed_crop_size_mm[::-1], dtype=np.float64) / spacing_zyx
    ).astype(int)
    if np.any(crop_size_zyx <= 0):
        raise ValueError(f"Invalid fixed crop size: {fixed_crop_size_mm}")
    bbox_min = coords.min(axis=0)
    bbox_max = coords.max(axis=0) + 1
    center = (bbox_min + bbox_max) / 2.0
    starts = np.floor(center - crop_size_zyx / 2.0).astype(int)
    ends = starts + crop_size_zyx
    slices = tuple(slice(max(start, 0), min(end, dim))
                   for start, end, dim in zip(starts, ends, img_arr.shape))
    pads = tuple((max(0, -start), max(0, end - dim))
                 for start, end, dim in zip(starts, ends, img_arr.shape))
    exceeded = any(before or after for before, after in pads)
    img_crop = np.pad(img_arr[slices], pads, mode="constant",
                      constant_values=image_pad_value)
    mask_crop = np.pad(mask_arr[slices], pads, mode="constant",
                       constant_values=0)
    coverage = float(np.count_nonzero(mask_crop) / len(coords))
    return img_crop, mask_crop, exceeded, coverage


def resize_to_shape(array: np.ndarray, output_shape_zyx, spacing_mm,
                    interpolator, default_pixel_value):
    """Resize a cropped array to the model's fixed tensor shape."""
    input_image = sitk.GetImageFromArray(array.astype(np.float32, copy=False))
    input_image.SetSpacing(tuple(float(value) for value in spacing_mm))
    input_size = input_image.GetSize()
    output_size = tuple(int(value) for value in output_shape_zyx[::-1])
    output_spacing = tuple(
        input_spacing * (input_dim - 1) / (output_dim - 1)
        if input_dim > 1 and output_dim > 1 else input_spacing
        for input_spacing, input_dim, output_dim in zip(
            input_image.GetSpacing(), input_size, output_size
        )
    )

    resampler = sitk.ResampleImageFilter()
    resampler.SetSize(output_size)
    resampler.SetOutputSpacing(output_spacing)
    resampler.SetOutputOrigin(input_image.GetOrigin())
    resampler.SetOutputDirection(input_image.GetDirection())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(float(default_pixel_value))
    resampler.SetInterpolator(
        sitk.sitkLinear if interpolator == "linear" else sitk.sitkNearestNeighbor
    )
    return sitk.GetArrayFromImage(resampler.Execute(input_image))


def clip_normalize(img_arr: np.ndarray, hu_clip):
    lo, hi = hu_clip
    arr = np.clip(img_arr, lo, hi)
    arr = (arr - lo) / max(hi - lo, 1e-6)
    return arr.astype(np.float32)


def augment(img: np.ndarray, mask: np.ndarray, cfg_aug: dict, rng: random.Random):
    """In-place-ish augmentation on numpy arrays, shape (D, H, W)."""
    from scipy.ndimage import rotate, shift

    if cfg_aug.get("random_flip_lr") and rng.random() < 0.5:
        img = np.flip(img, axis=2).copy()
        mask = np.flip(mask, axis=2).copy()

    deg = cfg_aug.get("random_rotation_deg", 0)
    if deg:
        for axes in [(0, 1), (0, 2), (1, 2)]:
            angle = rng.uniform(-deg, deg)
            img = rotate(img, angle, axes=axes, reshape=False, order=1, mode="nearest")
            mask = rotate(mask, angle, axes=axes, reshape=False, order=0, mode="nearest")

    trans_vox = cfg_aug.get("random_translation_voxels", 0)
    if trans_vox:
        shifts = [rng.uniform(-trans_vox, trans_vox) for _ in range(3)]
        img = shift(img, shifts, order=1, mode="nearest")
        mask = shift(mask, shifts, order=0, mode="nearest")

    scale = cfg_aug.get("random_intensity_shift_scale", 0)
    if scale:
        factor = 1.0 + rng.uniform(-scale, scale)
        shift_amt = rng.uniform(-scale, scale)
        img = np.clip(img * factor + shift_amt, 0.0, 1.0)

    mask = (mask > 0.5).astype(np.float32)
    return img.astype(np.float32), mask


class PFCDataset(Dataset):
    """
    rows: list of dicts with keys case_id, image_path, mask_path, label (0/1)
    cfg: the full loaded dl_config.yaml dict
    train: if True, applies augmentation.enabled_in_training_only settings
    """

    def __init__(self, rows, cfg, train: bool, seed: int = 2026):
        self.rows = rows
        self.cfg = cfg
        self.train = train
        self.seed = seed
        self._rng = None
        self._preprocessed_cache = {}
        self.spacing = cfg["preprocessing"]["resample_spacing_mm"]
        self.crop_margin_mm = cfg["preprocessing"]["crop_margin_mm"]
        self.min_crop_size_mm = cfg["preprocessing"].get("min_crop_size_mm", [96, 96, 96])
        self.fixed_crop_size_mm = cfg["preprocessing"].get("fixed_crop_size_mm")
        self.output_shape = cfg["preprocessing"].get("output_size_voxels", [96, 96, 96])
        self.hu_clip = cfg["preprocessing"]["hu_clip"]
        self.aug_cfg = cfg["augmentation"]

    def _get_rng(self):
        if self._rng is None:
            info = torch.utils.data.get_worker_info()
            worker_seed = self.seed + (info.id + 1 if info is not None else 0)
            self._rng = random.Random(worker_seed)
        return self._rng

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        cached = self._preprocessed_cache.get(i)
        if cached is None:
            img_sitk = sitk.ReadImage(row["image_path"])
            mask_sitk = sitk.ReadImage(row["mask_path"])

            img_sitk = resample_to_spacing(
                img_sitk, self.spacing,
                self.cfg["preprocessing"]["image_interpolator"],
                default_pixel_value=-1000.0,
            )
            mask_sitk = resample_to_spacing(
                mask_sitk, self.spacing,
                self.cfg["preprocessing"]["mask_interpolator"],
                default_pixel_value=0,
            )

            img_arr = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
            mask_arr = sitk.GetArrayFromImage(mask_sitk).astype(np.float32)
            mask_arr = (mask_arr > 0).astype(np.float32)

            if self.fixed_crop_size_mm is not None:
                img_crop, mask_crop, exceeded, coverage = crop_to_fixed_physical_size(
                    img_arr, mask_arr, self.spacing, self.fixed_crop_size_mm
                )
                mask_crop = (mask_crop > 0.5).astype(np.float32)
            else:
                img_crop, mask_crop, exceeded = crop_around_mask_bbox(
                    img_arr, mask_arr, self.spacing, self.crop_margin_mm,
                    self.min_crop_size_mm,
                )
                coverage = 1.0
                img_crop = resize_to_shape(
                    img_crop, self.output_shape, self.spacing, "linear", -1000.0
                )
                mask_crop = resize_to_shape(
                    mask_crop, self.output_shape, self.spacing, "nearest", 0
                )
                mask_crop = (mask_crop > 0.5).astype(np.float32)
            cached = (clip_normalize(img_crop, self.hu_clip), mask_crop, exceeded, coverage)
            self._preprocessed_cache[i] = cached

        img_crop, mask_crop, exceeded, coverage = cached
        img_crop = img_crop.copy()
        mask_crop = mask_crop.copy()

        # Check both dataset-level and config-level disable flags
        aug_enabled = (self.train and
                       self.aug_cfg.get("enabled_in_training_only", True) and
                       not self.cfg.get("training", {}).get("disable_augmentation", False))
        if aug_enabled:
            img_crop, mask_crop = augment(img_crop, mask_crop, self.aug_cfg, self._get_rng())

        volume = np.stack([img_crop, mask_crop], axis=0)  # (2, D, H, W)
        tensor = torch.from_numpy(volume).float()
        label = torch.tensor(float(row["label"]))
        return tensor, label, row["case_id"], exceeded, coverage


if __name__ == "__main__":
    # Smoke test only — not part of the pipeline run.
    import sys
    print("dataset.py loaded OK. Run via train_cv.py / evaluate_locked_test.py.")
    sys.exit(0)

"""Shared helpers used by 02_train_cv.py and 03_permutation_test.py.
Kept in its own module because filenames starting with a digit (the phase
scripts) cannot be imported directly in Python."""
import math

import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score


def rows_from_df(df):
    return [
        {"case_id": r.case_id, "image_path": r.image_path, "mask_path": r.mask_path, "label": r.y}
        for r in df.itertuples()
    ]


def augment_batch_on_device(volumes, cfg):
    if not cfg.get("enabled_in_training_only", True):
        return volumes

    batch_size, _, depth, height, width = volumes.shape
    images = volumes[:, :1]
    masks = volumes[:, 1:2]
    device = volumes.device
    dtype = volumes.dtype

    if cfg.get("random_flip_lr"):
        flip = torch.rand(batch_size, device=device) < 0.5
        images = torch.where(flip[:, None, None, None, None], images.flip(-1), images)
        masks = torch.where(flip[:, None, None, None, None], masks.flip(-1), masks)

    max_rotation = float(cfg.get("random_rotation_deg", 0))
    max_translation = float(cfg.get("random_translation_voxels", 0))
    if max_rotation or max_translation:
        angles = (
            (torch.rand(batch_size, 3, device=device, dtype=dtype) * 2 - 1)
            * math.radians(max_rotation)
        )
        ax, ay, az = angles.unbind(dim=1)
        zero = torch.zeros_like(ax)
        one = torch.ones_like(ax)
        cx, sx = torch.cos(ax), torch.sin(ax)
        cy, sy = torch.cos(ay), torch.sin(ay)
        cz, sz = torch.cos(az), torch.sin(az)

        rotate_x = torch.stack(
            (one, zero, zero, zero, cx, -sx, zero, sx, cx), dim=1
        ).reshape(batch_size, 3, 3)
        rotate_y = torch.stack(
            (cy, zero, sy, zero, one, zero, -sy, zero, cy), dim=1
        ).reshape(batch_size, 3, 3)
        rotate_z = torch.stack(
            (cz, -sz, zero, sz, cz, zero, zero, zero, one), dim=1
        ).reshape(batch_size, 3, 3)
        rotation = rotate_z @ rotate_y @ rotate_x

        theta = torch.zeros(batch_size, 3, 4, device=device, dtype=dtype)
        theta[:, :, :3] = rotation
        if max_translation:
            shifts = (
                (torch.rand(batch_size, 3, device=device, dtype=dtype) * 2 - 1)
                * max_translation
            )
            theta[:, 0, 3] = shifts[:, 0] * (2.0 / width)
            theta[:, 1, 3] = shifts[:, 1] * (2.0 / height)
            theta[:, 2, 3] = shifts[:, 2] * (2.0 / depth)

        grid = F.affine_grid(theta, images.shape, align_corners=False)
        images = F.grid_sample(
            images, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        masks = F.grid_sample(
            masks, grid, mode="nearest", padding_mode="border", align_corners=False
        )
        masks = (masks > 0.5).to(dtype)

    intensity_scale = float(cfg.get("random_intensity_shift_scale", 0))
    if intensity_scale:
        factor = 1 + (
            torch.rand(batch_size, 1, 1, 1, 1, device=device, dtype=dtype) * 2 - 1
        ) * intensity_scale
        offset = (
            torch.rand(batch_size, 1, 1, 1, 1, device=device, dtype=dtype) * 2 - 1
        ) * intensity_scale
        images = (images * factor + offset).clamp(0, 1)

    return torch.cat((images, masks), dim=1)


def train_epoch(
    net, loader, opt, loss_fn, device, augmentation_cfg=None,
    gradient_accumulation_steps=1,
):
    net.train()
    total_loss, total_samples = 0.0, 0
    accumulation_steps = max(1, int(gradient_accumulation_steps))
    num_batches = len(loader)
    opt.zero_grad(set_to_none=True)
    with torch.enable_grad():
        for batch_idx, batch in enumerate(loader):
            volumes, labels = batch[0], batch[1]
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if augmentation_cfg is not None:
                volumes = augment_batch_on_device(volumes, augmentation_cfg)
            logits, _ = net(volumes)
            loss = loss_fn(logits, labels)
            accumulation_start = (batch_idx // accumulation_steps) * accumulation_steps
            accumulation_count = min(
                accumulation_steps, num_batches - accumulation_start
            )
            (loss / accumulation_count).backward()
            if (batch_idx + 1) % accumulation_steps == 0 or batch_idx + 1 == num_batches:
                opt.step()
                opt.zero_grad(set_to_none=True)
            total_loss += loss.item() * len(labels)
            total_samples += len(labels)
    return total_loss / total_samples


def evaluate_epoch(net, loader, loss_fn, device):
    net.eval()
    all_logits, all_labels, total_loss = [], [], 0.0
    with torch.no_grad():
        for batch in loader:
            volumes, labels = batch[0], batch[1]
            volumes = volumes.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits, _ = net(volumes)
            loss = loss_fn(logits, labels)
            total_loss += loss.item() * len(labels)
            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())
    all_logits = torch.cat(all_logits).numpy()
    all_labels = torch.cat(all_labels).numpy()
    auc = roc_auc_score(all_labels, all_logits) if len(set(all_labels)) > 1 else float("nan")
    return total_loss / len(all_labels), auc

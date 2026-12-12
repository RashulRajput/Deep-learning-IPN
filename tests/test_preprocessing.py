import importlib.util
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch
from pathlib import Path

import numpy as np
import SimpleITK as sitk
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from dataset import crop_around_mask_bbox, resample_to_spacing, resize_to_shape  # noqa: E402
from model import AttentionMILPool  # noqa: E402
from train_cv_helpers import train_epoch  # noqa: E402

TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "02_train_cv.py"
SPEC = importlib.util.spec_from_file_location("train_cv_script", TRAIN_SCRIPT)
train_cv_script = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(train_cv_script)


class PreprocessingTests(unittest.TestCase):
    def test_resampling_uses_explicit_ct_and_mask_backgrounds(self):
        image = sitk.GetImageFromArray(np.full((3, 3, 3), 50, dtype=np.int16))
        image.SetSpacing((2.0, 2.0, 2.0))
        ct = resample_to_spacing(image, [1.0, 1.0, 1.0], "linear", -1000.0)
        self.assertEqual(sitk.GetArrayFromImage(ct)[0, 0, -1], -1000)

        mask = sitk.GetImageFromArray(np.ones((3, 3, 3), dtype=np.uint16))
        mask.SetSpacing((2.0, 2.0, 2.0))
        resampled_mask = resample_to_spacing(mask, [1.0, 1.0, 1.0], "nearest", 0)
        self.assertEqual(sitk.GetArrayFromImage(resampled_mask)[0, 0, -1], 0)

    def test_bbox_crop_keeps_margin_and_large_masks(self):
        image = np.full((180, 180, 180), 10, dtype=np.float32)
        mask = np.zeros_like(image)
        mask[40:140, 40:140, 40:140] = 1

        img_crop, mask_crop, exceeded = crop_around_mask_bbox(
            image, mask, [1.5, 1.5, 1.5], 15, [96, 96, 96]
        )
        self.assertEqual(img_crop.shape, (120, 120, 120))
        self.assertEqual(mask_crop.shape, (120, 120, 120))
        self.assertFalse(exceeded)
        self.assertEqual(mask_crop[0, 60, 60], 0)

    def test_small_crop_meets_minimum_and_resizes_to_fixed_shape(self):
        image = np.full((100, 100, 100), 10, dtype=np.float32)
        mask = np.zeros_like(image)
        mask[48:52, 48:52, 48:52] = 1

        img_crop, mask_crop, _ = crop_around_mask_bbox(
            image, mask, [1.5, 1.5, 1.5], 15, [96, 96, 96]
        )
        self.assertEqual(img_crop.shape, (64, 64, 64))

        resized_image = resize_to_shape(img_crop, [96, 96, 96], [1.5] * 3, "linear", -1000)
        resized_mask = resize_to_shape(mask_crop, [96, 96, 96], [1.5] * 3, "nearest", 0)
        self.assertEqual(resized_image.shape, (96, 96, 96))
        self.assertEqual(resized_mask.shape, (96, 96, 96))
        self.assertTrue(set(np.unique(resized_mask)).issubset({0.0, 1.0}))

    def test_unit_patches_preserve_all_27_spatial_instances(self):
        pool = AttentionMILPool(4, patch_size=(1, 1, 1))
        _, weights = pool(torch.randn(2, 4, 3, 3, 3))
        self.assertEqual(tuple(weights.shape), (2, 27))

    def test_checkpoint_is_written_atomically_and_can_be_loaded(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "fold0_latest.pt"
            train_cv_script.save_checkpoint({"epoch": 3}, path)

            self.assertTrue(path.is_file())
            self.assertFalse(path.with_name(f".{path.name}.tmp").exists())
            checkpoint = torch.load(path, map_location="cpu")
            self.assertEqual(checkpoint["epoch"], 3)

    def test_interrupted_training_resumes_at_next_epoch(self):
        class TinyModel(torch.nn.Module):
            def __init__(self, _cfg):
                super().__init__()
                self.backbone = torch.nn.Linear(1, 1)

            def param_groups(self, _cfg):
                return [{"params": self.parameters(), "lr": 0.01}]

        dataset = torch.utils.data.TensorDataset(torch.zeros(1, 1))
        cfg = {
            "seed": 1,
            "training": {
                "batch_size": 1,
                "weight_decay": 0,
                "early_stopping_patience": 10,
                "max_epochs": 2,
            },
            "augmentation": {"enabled_in_training_only": False},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            best_path = Path(temp_dir) / "fold0_best.pt"
            latest_path = Path(temp_dir) / "fold0_latest.pt"
            common_patches = (
                patch.object(train_cv_script, "PFCDataset", return_value=dataset),
                patch.object(train_cv_script, "AttentionCultureNet", TinyModel),
                patch.object(train_cv_script, "wrap_model_for_gpus", side_effect=lambda net, _ids: net),
            )
            with common_patches[0], common_patches[1], common_patches[2], \
                    patch.object(train_cv_script, "train_epoch", return_value=0.5), \
                    patch.object(
                        train_cv_script, "evaluate_epoch",
                        side_effect=[(0.5, 0.5), (0.6, 0.6), (0.5, 0.5), (0.6, 0.4)],
                    ):
                history, _, _ = train_cv_script.train_one_model(
                    [], [], cfg, torch.device("cpu"), [], Mock(),
                    best_path, latest_path, num_workers=0,
                )
            self.assertEqual(len(history), 2)
            saved = torch.load(latest_path, map_location="cpu")
            self.assertEqual(saved["epoch"], 1)
            self.assertIn("optimizer_state", saved)

            cfg["training"]["max_epochs"] = 3
            with common_patches[0], common_patches[1], common_patches[2], \
                    patch.object(train_cv_script, "train_epoch", return_value=0.5), \
                    patch.object(
                        train_cv_script, "evaluate_epoch",
                        side_effect=[
                            (0.5, 0.5), (0.5, 0.5),
                            (0.5, 0.6), (0.6, 0.7),
                        ],
                    ):
                resumed_history, _, _ = train_cv_script.train_one_model(
                    [], [], cfg, torch.device("cpu"), [], Mock(),
                    best_path, latest_path, num_workers=0, resume=True,
                )

            self.assertEqual([row["epoch"] for row in resumed_history], [0, 1, 2])
            saved = torch.load(latest_path, map_location="cpu")
            self.assertEqual(saved["epoch"], 2)

    def test_legacy_best_checkpoint_warm_starts_and_writes_latest(self):
        class TinyModel(torch.nn.Module):
            def __init__(self, _cfg):
                super().__init__()
                self.backbone = torch.nn.Linear(1, 1)

            def param_groups(self, _cfg):
                return [{"params": self.parameters(), "lr": 0.01}]

        dataset = torch.utils.data.TensorDataset(torch.zeros(1, 1))
        cfg = {
            "seed": 1,
            "training": {
                "batch_size": 1,
                "weight_decay": 0,
                "early_stopping_patience": 10,
                "max_epochs": 3,
            },
            "augmentation": {"enabled_in_training_only": False},
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            best_path = Path(temp_dir) / "fold1_best.pt"
            latest_path = Path(temp_dir) / "fold1_latest.pt"
            model = TinyModel(cfg)
            train_cv_script.save_checkpoint(
                {"model_state": model.state_dict(), "epoch": 1, "val_auc": 0.6},
                best_path,
            )

            with patch.object(train_cv_script, "PFCDataset", return_value=dataset), \
                    patch.object(train_cv_script, "AttentionCultureNet", TinyModel), \
                    patch.object(
                        train_cv_script, "wrap_model_for_gpus",
                        side_effect=lambda net, _ids: net,
                    ), \
                    patch.object(train_cv_script, "train_epoch", return_value=0.5), \
                    patch.object(
                        train_cv_script, "evaluate_epoch",
                        side_effect=[(0.5, 0.5), (0.6, 0.7)],
                    ):
                history, best_auc, best_epoch = train_cv_script.train_one_model(
                    [], [], cfg, torch.device("cpu"), [], Mock(),
                    best_path, latest_path, num_workers=0, resume=True,
                )

            self.assertEqual([row["epoch"] for row in history], [1, 2])
            self.assertEqual(best_auc, 0.7)
            self.assertEqual(best_epoch, 2)
            latest = torch.load(latest_path, map_location="cpu")
            self.assertEqual(latest["epoch"], 2)
            self.assertIn("optimizer_state", latest)

    def test_gradient_accumulation_matches_large_batch_update(self):
        class LinearLogit(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = torch.nn.Linear(1, 1, bias=False)

            def forward(self, volumes):
                return self.linear(volumes).squeeze(-1), None

        volumes = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
        labels = torch.tensor([0.0, 0.0, 1.0, 1.0])
        ids = torch.arange(4)
        metadata = torch.zeros(4)
        micro_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(volumes, labels, ids, metadata),
            batch_size=1,
        )
        full_loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(volumes, labels, ids, metadata),
            batch_size=4,
        )
        accumulated = LinearLogit()
        full_batch = LinearLogit()
        full_batch.load_state_dict(accumulated.state_dict())
        accumulated_opt = torch.optim.SGD(accumulated.parameters(), lr=0.1)
        full_opt = torch.optim.SGD(full_batch.parameters(), lr=0.1)

        train_epoch(
            accumulated, micro_loader, accumulated_opt,
            torch.nn.BCEWithLogitsLoss(), torch.device("cpu"),
            gradient_accumulation_steps=4,
        )
        train_epoch(
            full_batch, full_loader, full_opt,
            torch.nn.BCEWithLogitsLoss(), torch.device("cpu"),
        )

        torch.testing.assert_close(
            accumulated.linear.weight, full_batch.linear.weight
        )


if __name__ == "__main__":
    unittest.main()

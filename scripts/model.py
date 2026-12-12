"""
3D ResNet-18 backbone + attention-MIL pooling over spatial patches of the
final feature map + a linear classifier head.

Tries MONAI's resnet18 (spatial_dims=3) first, since it supports loading
pretrained weights more easily; falls back to a small manual 3D ResNet if
MONAI isn't installed. Either way the public interface (AttentionCultureNet)
is the same.
"""
import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger("dl_pipeline")


def _manual_resnet3d_18(in_channels=2):
    """Minimal 3D ResNet-18-style backbone, used only if MONAI is unavailable."""

    class BasicBlock3D(nn.Module):
        def __init__(self, in_c, out_c, stride=1):
            super().__init__()
            self.conv1 = nn.Conv3d(in_c, out_c, 3, stride=stride, padding=1, bias=False)
            self.bn1 = nn.BatchNorm3d(out_c)
            self.conv2 = nn.Conv3d(out_c, out_c, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm3d(out_c)
            self.downsample = None
            if stride != 1 or in_c != out_c:
                self.downsample = nn.Sequential(
                    nn.Conv3d(in_c, out_c, 1, stride=stride, bias=False),
                    nn.BatchNorm3d(out_c),
                )

        def forward(self, x):
            identity = x
            out = F.relu(self.bn1(self.conv1(x)), inplace=True)
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            return F.relu(out + identity, inplace=True)

    class ResNet3D(nn.Module):
        def __init__(self, in_channels, layers=(2, 2, 2, 2), widths=(64, 128, 256, 512)):
            super().__init__()
            self.stem = nn.Sequential(
                nn.Conv3d(in_channels, widths[0], 7, stride=2, padding=3, bias=False),
                nn.BatchNorm3d(widths[0]),
                nn.ReLU(inplace=True),
                nn.MaxPool3d(3, stride=2, padding=1),
            )
            blocks = []
            in_c = widths[0]
            for i, (n, w) in enumerate(zip(layers, widths)):
                stride = 1 if i == 0 else 2
                blocks.append(BasicBlock3D(in_c, w, stride=stride))
                for _ in range(n - 1):
                    blocks.append(BasicBlock3D(w, w))
                in_c = w
            self.blocks = nn.Sequential(*blocks)
            self.out_channels = widths[-1]

        def forward(self, x):
            x = self.stem(x)
            x = self.blocks(x)
            return x  # (B, C, d, h, w) feature map, not pooled

    return ResNet3D(in_channels)


class MonaiResNetFeatureExtractor(nn.Module):
    """Extracts the 5D (B, C, D, H, W) feature map from a MONAI 3D ResNet
    before global average pooling and flattening."""

    def __init__(self, resnet: nn.Module):
        super().__init__()
        self.resnet = resnet

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r = self.resnet
        x = r.conv1(x)
        x = r.bn1(x)
        x = r.act(x)
        if not r.no_max_pool:
            x = r.maxpool(x)
        x = r.layer1(x)
        x = r.layer2(x)
        x = r.layer3(x)
        x = r.layer4(x)
        return x


def build_backbone(cfg):
    in_channels = cfg["model"]["input_channels"]
    source = cfg["model"].get("pretrained_source")
    try:
        import monai.networks.nets as monai_nets
        from monai.networks.nets.resnet import get_medicalnet_pretrained_resnet_args

        kwargs = {"spatial_dims": 3, "n_input_channels": in_channels, "feed_forward": False}
        if source == "medicalnet":
            bias_downsample, shortcut_type = get_medicalnet_pretrained_resnet_args(18)
            kwargs["bias_downsample"] = bias_downsample
            kwargs["shortcut_type"] = shortcut_type
        resnet = monai_nets.resnet18(**kwargs)
        backbone = MonaiResNetFeatureExtractor(resnet)
        logger.info("Using MONAI resnet18 (spatial_dims=3, shortcut=%s, bias_downsample=%s) backbone.",
                    kwargs.get("shortcut_type", "B"), kwargs.get("bias_downsample", True))
        out_channels = 512
        return backbone, out_channels, "monai"
    except ImportError:
        logger.warning("MONAI not installed. Falling back to manual 3D ResNet-18. "
                        "This is a materially different, less-tested backbone — "
                        "note this in the report.")
        backbone = _manual_resnet3d_18(in_channels)
        return backbone, backbone.out_channels, "manual"


def maybe_load_pretrained(backbone, cfg):
    path = cfg["model"].get("pretrained_weights_path")
    source = cfg["model"].get("pretrained_source")
    target = backbone.resnet if hasattr(backbone, "resnet") else backbone

    state = None
    origin = None
    if path:
        try:
            state = torch.load(path, map_location="cpu")
            origin = path
        except Exception as e:  # noqa: BLE001
            logger.error("Failed to load pretrained weights from %s: %s. "
                         "Falling back to random initialization.", path, e)
            return backbone, False
    elif source == "medicalnet" and hasattr(backbone, "resnet"):
        try:
            from monai.networks.nets.resnet import get_pretrained_resnet_medicalnet
            state = get_pretrained_resnet_medicalnet(18, device="cpu", datasets23=True)
            origin = "MONAI MedicalNet (resnet18, 23datasets)"
        except Exception as e:  # noqa: BLE001
            logger.warning(
                "Could not load MedicalNet pretrained weights via MONAI (%s). "
                "Training from random initialization — flag this clearly in the report.", e
            )
            return backbone, False
    else:
        logger.warning(
            "No pretrained_weights_path set in config (pretrained_source=%s). "
            "Training from random initialization. This is a materially "
            "different, higher-risk setup than fine-tuning from pretrained "
            "weights — flag this clearly in the report.", source
        )
        return backbone, False

    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = {k.replace("module.", ""): v for k, v in state.items()}

    # Adapt 1-channel MedicalNet conv1 weights to multi-channel input (image + mask).
    if "conv1.weight" in state and hasattr(target, "conv1"):
        src_w = state["conv1.weight"]
        dst_w = target.conv1.weight
        if src_w.shape != dst_w.shape and src_w.shape[1] == 1 and dst_w.shape[1] > 1:
            # Initialize extra channels as a scaled copy of the image channel (0.5x)
            # instead of zeros, so the mask channel has signal from the start.
            expanded = torch.zeros_like(dst_w)
            expanded[:, 0:1, ...] = src_w
            if dst_w.shape[1] >= 2:
                expanded[:, 1:2, ...] = src_w * 0.5
            state["conv1.weight"] = expanded
            logger.info("Adapted conv1.weight from %s to %s (channel 0 = MedicalNet, channel 1 = 0.5x copy).",
                        tuple(src_w.shape), tuple(dst_w.shape))

    missing, unexpected = target.load_state_dict(state, strict=False)
    logger.info("Loaded pretrained weights from %s (missing=%d, unexpected=%d)",
                origin, len(missing), len(unexpected))
    return backbone, True


class AttentionMILPool(nn.Module):
    """Splits the backbone's final feature map into non-overlapping 3D
    patches, scores each patch with a small attention network, and returns
    the attention-weighted sum plus the attention weights (for later
    inspection / saving as attention maps)."""

    def __init__(self, channels, patch_size=(4, 4, 4), hidden=128):
        super().__init__()
        self.patch_size = patch_size
        self.attn = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, feat_map):
        # feat_map: (B, C, D, H, W)
        B, C, D, H, W = feat_map.shape
        pd, ph, pw = self.patch_size
        pd, ph, pw = min(pd, D), min(ph, H), min(pw, W)
        pooled = F.adaptive_avg_pool3d(
            feat_map, (max(1, D // pd), max(1, H // ph), max(1, W // pw))
        )
        B, C, d, h, w = pooled.shape
        patches = pooled.view(B, C, d * h * w).permute(0, 2, 1)  # (B, N, C)
        scores = self.attn(patches)  # (B, N, 1)
        weights = torch.softmax(scores, dim=1)  # (B, N, 1)
        pooled_vec = (weights * patches).sum(dim=1)  # (B, C)
        return pooled_vec, weights.squeeze(-1)  # weights: (B, N) for attention maps


class AttentionCultureNet(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        backbone, out_channels, kind = build_backbone(cfg)
        backbone, loaded = maybe_load_pretrained(backbone, cfg)
        self.backbone = backbone
        self.backbone_kind = kind
        self.pretrained_loaded = loaded
        patch_size = tuple(cfg["model"]["attention"]["patch_size"])
        self.pool = AttentionMILPool(out_channels, patch_size=patch_size)
        self.dropout = nn.Dropout(p=cfg["model"].get("dropout", 0.0))
        self.classifier = nn.Linear(out_channels, 1)
        logger.info("Classifier dropout: %.2f", self.dropout.p)
        self._frozen_backbone_modules = []

        if cfg["model"].get("freeze_backbone", False):
            for p in self.backbone.parameters():
                p.requires_grad = False
            self._frozen_backbone_modules = [self.backbone]
            logger.info("Backbone frozen (freeze_backbone=true in config).")
        elif cfg["model"].get("freeze_early_blocks", False):
            resnet = getattr(self.backbone, "resnet", None)
            required = ("conv1", "bn1", "layer1", "layer2")
            if resnet is None or any(not hasattr(resnet, name) for name in required):
                raise RuntimeError("freeze_early_blocks requires a ResNet backbone with conv1, bn1, layer1, and layer2")
            self._frozen_backbone_modules = [getattr(resnet, name) for name in required]
            for module in self._frozen_backbone_modules:
                for p in module.parameters():
                    p.requires_grad = False
            logger.info("Early ResNet blocks frozen: conv1, bn1, layer1, layer2; layer3, layer4, attention pool, and classifier remain trainable.")

    def train(self, mode=True):
        super().train(mode)
        if mode:
            for module in self._frozen_backbone_modules:
                module.eval()
        return self

    def forward(self, x):
        feat_map = self.backbone(x)
        if feat_map.dim() != 5:
            raise RuntimeError(
                f"Expected a 5D feature map (B,C,D,H,W) from the backbone, got shape "
                f"{tuple(feat_map.shape)}. Check build_backbone() for the MONAI/manual path."
            )
        pooled_vec, attn_weights = self.pool(feat_map)
        logit = self.classifier(self.dropout(pooled_vec)).squeeze(-1)
        return logit, attn_weights

    def param_groups(self, cfg):
        """Discriminative learning rates: lower for backbone, higher for head."""
        return [
            {"params": self.backbone.parameters(), "lr": cfg["training"]["backbone_lr"]},
            {"params": list(self.pool.parameters()) + list(self.classifier.parameters()),
             "lr": cfg["training"]["head_lr"]},
        ]


if __name__ == "__main__":
    # Smoke test with a dummy config and a small random volume.
    import yaml
    dummy_cfg = {
        "model": {"input_channels": 2, "pretrained_source": None,
                  "pretrained_weights_path": None, "freeze_backbone": False,
                  "attention": {"patch_size": [4, 4, 4]}},
        "training": {"backbone_lr": 1e-4, "head_lr": 1e-3},
    }
    logging.basicConfig(level=logging.INFO)
    net = AttentionCultureNet(dummy_cfg)
    x = torch.randn(2, 2, 64, 64, 64)
    logit, attn = net(x)
    print("logit shape:", logit.shape, "attn shape:", attn.shape)

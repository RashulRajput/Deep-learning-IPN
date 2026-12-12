"""Shared utilities: config loading, seeding, logging."""
import logging
import os
import random
import sys
from pathlib import Path

import numpy as np
import yaml


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)
    return cfg


def set_global_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def setup_logging(log_path: str, name: str = "dl_pipeline") -> logging.Logger:
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = []

    fh = logging.FileHandler(log_path)
    fh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(fh)

    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(sh)

    return logger


def log_environment(logger: logging.Logger):
    import platform
    logger.info("Python: %s", platform.python_version())
    try:
        import torch
        logger.info("PyTorch: %s | CUDA available: %s | CUDA version: %s",
                     torch.__version__, torch.cuda.is_available(), torch.version.cuda)
        if torch.cuda.is_available():
            count = torch.cuda.device_count()
            logger.info("CUDA visible GPU count: %d", count)
            for idx in range(count):
                props = torch.cuda.get_device_properties(idx)
                mem_gib = props.total_memory / (1024 ** 3)
                logger.info("GPU %d: %s | total_memory=%.2f GiB", idx, props.name, mem_gib)
    except ImportError:
        logger.warning("PyTorch not importable at environment-log time.")
    try:
        import monai
        logger.info("MONAI: %s", monai.__version__)
    except ImportError:
        logger.warning("MONAI not installed — model.py will use the manual 3D ResNet fallback.")
    try:
        import SimpleITK as sitk
        logger.info("SimpleITK: %s", sitk.Version.VersionString())
    except ImportError:
        logger.error("SimpleITK not installed — required for Phase 0/1.")


def resolve_num_workers(cfg: dict, logger: logging.Logger = None) -> int:
    """Return configured num_workers if non-null, otherwise os.cpu_count()."""
    cfg_workers = cfg.get("training", {}).get("num_workers")
    if cfg_workers is not None:
        n = int(cfg_workers)
        if logger:
            logger.info("DataLoader num_workers (config override): %d", n)
        return n
    n = os.cpu_count() or 1
    if logger:
        logger.info("DataLoader num_workers (os.cpu_count()): %d", n)
    return n


def resolve_training_device(cfg: dict, logger: logging.Logger):
    import torch

    gpu_ids = cfg.get("training", {}).get("gpu_ids", [0])
    if gpu_ids is None:
        gpu_ids = [0] if torch.cuda.is_available() else []
    if not isinstance(gpu_ids, (list, tuple)):
        raise ValueError("training.gpu_ids must be a list of CUDA device IDs")
    gpu_ids = [int(gpu_id) for gpu_id in gpu_ids]

    if not torch.cuda.is_available():
        if gpu_ids:
            raise RuntimeError(
                f"CUDA GPUs {gpu_ids} were configured, but CUDA is unavailable"
            )
        device = torch.device("cpu")
        logger.info("Using CPU")
        return device, gpu_ids
    if not gpu_ids:
        device = torch.device("cpu")
        logger.info("No CUDA GPUs configured; using CPU")
        return device, gpu_ids
    if len(set(gpu_ids)) != len(gpu_ids):
        raise ValueError(f"training.gpu_ids contains duplicates: {gpu_ids}")
    n_gpus = torch.cuda.device_count()
    invalid_ids = [gpu_id for gpu_id in gpu_ids if gpu_id < 0 or gpu_id >= n_gpus]
    if invalid_ids:
        raise ValueError(
            f"Configured CUDA IDs {invalid_ids} are invalid; {n_gpus} CUDA GPUs are visible"
        )

    torch.cuda.set_device(gpu_ids[0])
    device = torch.device(f"cuda:{gpu_ids[0]}")
    logger.info("Using CUDA device IDs %s", gpu_ids)
    return device, gpu_ids


def wrap_model_for_gpus(model, gpu_ids):
    import torch

    if len(gpu_ids) > 1:
        return torch.nn.DataParallel(
            model, device_ids=gpu_ids, output_device=gpu_ids[0]
        )
    return model

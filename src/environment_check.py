"""Capture portable Python/PyTorch hardware details for reproducible runs."""

from __future__ import annotations

import platform
from importlib.metadata import version

import torch


def get_environment_report() -> dict[str, object]:
    cuda_available = torch.cuda.is_available()
    return {
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "device": "cuda:0" if cuda_available else "cpu",
        "dependencies": {
            package: version(package)
            for package in ("numpy", "pandas", "torch", "einops", "huggingface_hub", "matplotlib", "tqdm", "safetensors", "scikit-learn", "Pillow", "psutil")
        },
    }

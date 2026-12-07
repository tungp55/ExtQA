"""Small runtime helpers: device selection, mixed precision, seeding, GPU memory."""

from __future__ import annotations

import logging
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(spec: str = "auto") -> torch.device:
    """``auto`` picks CUDA when available, otherwise CPU. Any torch device string also works."""
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def native_bf16_supported(device: torch.device | int | None = None) -> bool:
    """True when the GPU has *native* bf16 arithmetic (compute capability 8.0 or newer).

    ``torch.cuda.is_bf16_supported()`` also returns True on a T4 (capability 7.5), where bf16 is
    only emulated: measured on a T4 it was about 4x slower and used 1.8x more VRAM than fp16.
    """
    if not torch.cuda.is_available():
        return False
    major, _ = torch.cuda.get_device_capability(device)
    return major >= 8


def resolve_precision(precision: str, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """Decide the autocast dtype for ``precision`` in {auto, bf16, fp16, fp32}.

    ``auto`` uses bf16 on GPUs with native bf16 (L4, A100, RTX 40xx: capability >= 8) and fp16
    otherwise (T4). An explicit ``bf16`` is always honoured.

    Returns:
        ``(autocast_dtype, needs_grad_scaler)``. ``autocast_dtype`` is ``None`` for plain fp32.
        Only fp16 needs a gradient scaler.
    """
    if device.type != "cuda" or precision == "fp32":
        return None, False

    if precision == "auto":
        precision = "bf16" if native_bf16_supported(device) else "fp16"
    if precision == "bf16":
        return torch.bfloat16, False
    if precision == "fp16":
        return torch.float16, True
    raise ValueError(f"Unknown precision {precision!r}; use auto, bf16, fp16 or fp32")


def gpu_memory_gb(device: torch.device) -> dict[str, float]:
    """Allocated / peak / total GPU memory in GB (zeros on CPU)."""
    if device.type != "cuda":
        return {"allocated": 0.0, "peak": 0.0, "total": 0.0}
    gigabyte = 1024**3
    return {
        "allocated": torch.cuda.memory_allocated(device) / gigabyte,
        "peak": torch.cuda.max_memory_allocated(device) / gigabyte,
        "total": torch.cuda.get_device_properties(device).total_memory / gigabyte,
    }


def synchronize(device: torch.device) -> None:
    """Wait for queued GPU work (needed for honest timings)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def setup_console_logging(level: int = logging.INFO) -> None:
    """Print ``extqa`` log messages to the console (for scripts that have no run folder)."""
    package_logger = logging.getLogger("extqa")
    if any(isinstance(h, logging.StreamHandler) for h in package_logger.handlers):
        return
    handler = logging.StreamHandler()
    handler.setFormatter(
        logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s", "%Y-%m-%d %H:%M:%S")
    )
    package_logger.addHandler(handler)
    package_logger.setLevel(level)

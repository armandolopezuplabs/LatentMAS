"""
Device compatibility utilities for LatentMAS on CUDA, MPS (Apple Silicon), and CPU.
"""

import platform
import warnings

import torch


def get_device(requested: str = None) -> torch.device:
    """Return the best available device.

    Priority: explicit request > CUDA > MPS > CPU.
    On macOS, defaults to MPS when available.
    """
    if requested is not None and requested not in ("auto", ""):
        return torch.device(requested)

    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_dtype(device: torch.device = None) -> torch.dtype:
    """Return the optimal dtype for the given device.

    - CUDA: bfloat16
    - MPS: float16 (bfloat16 has limited support on MPS)
    - CPU: float32
    """
    if device is None:
        device = get_device()

    if device.type == "cuda":
        return torch.bfloat16
    if device.type == "mps":
        return torch.float16
    return torch.float32


def empty_cache(device: torch.device = None) -> None:
    """Clear GPU/MPS memory cache."""
    if device is None:
        device = get_device()

    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def synchronize(device: torch.device = None) -> None:
    """Synchronize device (useful before timing measurements)."""
    if device is None:
        device = get_device()

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def get_memory_usage(device: torch.device = None) -> float:
    """Return current device memory usage in GB."""
    if device is None:
        device = get_device()

    if device.type == "cuda":
        return torch.cuda.memory_allocated() / 1024**3
    if device.type == "mps":
        return torch.mps.driver_allocated_memory() / 1024**3
    return 0.0


def safe_to_device(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Move tensor to device with MPS fallback.

    If the .to() call fails on MPS (unsupported op), falls back to CPU.
    """
    try:
        return tensor.to(device)
    except RuntimeError as e:
        if device.type == "mps" and ("MPS" in str(e) or "not currently supported" in str(e)):
            warnings.warn(f"MPS fallback to CPU for tensor op: {e}")
            return tensor.to("cpu")
        raise


def is_mps() -> bool:
    """Check if the current default device is MPS."""
    return torch.backends.mps.is_available()


def is_cuda() -> bool:
    """Check if CUDA is available."""
    return torch.cuda.is_available()

"""Compute-device resolution: CUDA -> MPS -> CPU, never hardcoded.

This module is intentionally torch-optional: if PyTorch is not installed
(e.g. in a lightweight CI environment that only exercises tracking/event
logic), device resolution degrades gracefully to ``"cpu"`` instead of
raising an ImportError.
"""

from __future__ import annotations

from .logger import get_logger

logger = get_logger()

VALID_DEVICES = {"cpu", "cuda", "mps"}


def resolve_device(requested: str = "auto") -> str:
    """Resolve the compute device to use for inference.

    Args:
        requested: One of "auto", "cpu", "cuda", "mps". "auto" probes the
            runtime for the best available accelerator.

    Returns:
        A concrete device string: "cpu", "cuda", or "mps".

    Raises:
        ValueError: if an explicitly requested device is unsupported or
            unavailable on this machine.
    """
    requested = (requested or "auto").lower()
    if requested != "auto" and requested not in VALID_DEVICES:
        raise ValueError(
            f"Unsupported device '{requested}'. Expected one of {sorted(VALID_DEVICES)} or 'auto'."
        )

    try:
        import torch
    except ImportError:
        torch = None  # type: ignore[assignment]

    if requested == "cpu":
        return "cpu"

    if requested == "cuda":
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        raise ValueError("CUDA was requested but is not available on this machine.")

    if requested == "mps":
        if torch is not None and getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        raise ValueError("MPS was requested but is not available on this machine.")

    # auto
    if torch is not None:
        if torch.cuda.is_available():
            logger.info("Device auto-detect: CUDA available.")
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            logger.info("Device auto-detect: Apple MPS available.")
            return "mps"

    logger.info("Device auto-detect: falling back to CPU.")
    return "cpu"

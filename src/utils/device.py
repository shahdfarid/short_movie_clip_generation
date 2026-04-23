from __future__ import annotations

from typing import Tuple


def detect_device() -> Tuple[str, bool]:
    try:
        import torch
    except Exception:
        return "cpu", False

    if torch.cuda.is_available():
        return "cuda", True
    return "cpu", False


def require_cuda_or_raise() -> None:
    device, has_cuda = detect_device()
    if not has_cuda:
        raise RuntimeError(
            "CUDA GPU was not detected. Use Google Colab GPU runtime for generation, "
            "or run Streamlit locally in browse-only mode."
        )

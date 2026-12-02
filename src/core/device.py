from __future__ import annotations


def resolve_device(preferred: str | None = None) -> str:
    """
    Resolve a runtime device string.

    Returns CUDA when requested and available, otherwise CPU.
    """
    device = str(preferred or "auto").strip().lower()
    if not device or device == "auto":
        return "cuda:0" if _cuda_available() else "cpu"
    if device in {"gpu", "cuda"}:
        return "cuda:0" if _cuda_available() else "cpu"
    if device.startswith("cuda"):
        return device if _cuda_available() else "cpu"
    return device


def resolve_paddle_use_gpu(preferred: str | None = None) -> bool:
    device = str(preferred or "auto").strip().lower()
    if device in {"cpu", "cpu:0", "none"}:
        return False
    if device in {"gpu", "cuda", "auto"} or device.startswith("cuda"):
        return _paddle_cuda_available()
    return False


def _cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def _paddle_cuda_available() -> bool:
    try:
        import paddle

        return bool(getattr(paddle, "is_compiled_with_cuda", lambda: False)())
    except Exception:
        return False

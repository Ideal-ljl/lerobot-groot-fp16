"""Hardware identity for SmolVLA reference outputs."""

from pathlib import Path


def board_model() -> str:
    model = Path("/proc/device-tree/model")
    return model.read_bytes().rstrip(b"\0").decode() if model.is_file() else ""


def is_orin_nx(gpu: str, board: str) -> bool:
    """CUDA commonly reports just 'Orin', also used by AGX Orin and Orin Nano."""
    gpu_name = gpu.casefold()
    return "orin" in gpu_name and ("orin nx" in board.casefold() or "orin nx" in gpu_name)

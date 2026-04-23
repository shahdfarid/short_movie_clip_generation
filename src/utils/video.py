from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def pil_to_numpy(frames: Iterable[Image.Image]) -> List[np.ndarray]:
    result: List[np.ndarray] = []
    for frame in frames:
        if not isinstance(frame, Image.Image):
            frame = Image.fromarray(frame)
        result.append(np.array(frame.convert("RGB"), dtype=np.uint8))
    return result


def numpy_to_pil(frames: Iterable[np.ndarray]) -> List[Image.Image]:
    return [Image.fromarray(frame.astype(np.uint8)) for frame in frames]


def save_frames(frames: Iterable[Image.Image], folder: str | Path, prefix: str = "frame") -> None:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for idx, frame in enumerate(frames):
        frame.save(folder / f"{prefix}_{idx:04d}.png")


def write_video(frames: Iterable[Image.Image], output_path: str | Path, fps: int = 8) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(output_path.as_posix(), fps=fps, codec="libx264", quality=8)
    for frame in pil_to_numpy(frames):
        writer.append_data(frame)
    writer.close()
    return output_path

from __future__ import annotations

from typing import List

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from src.utils.video import numpy_to_pil, pil_to_numpy


def _warp_previous_frame(previous_rgb: np.ndarray, current_rgb: np.ndarray) -> np.ndarray:
    prev_gray = cv2.cvtColor(previous_rgb, cv2.COLOR_RGB2GRAY)
    curr_gray = cv2.cvtColor(current_rgb, cv2.COLOR_RGB2GRAY)

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=0.5,
        levels=3,
        winsize=21,
        iterations=3,
        poly_n=5,
        poly_sigma=1.2,
        flags=0,
    )

    h, w = flow.shape[:2]
    grid_x, grid_y = np.meshgrid(np.arange(w), np.arange(h))
    map_x = (grid_x + flow[:, :, 0]).astype(np.float32)
    map_y = (grid_y + flow[:, :, 1]).astype(np.float32)

    warped = cv2.remap(
        previous_rgb,
        map_x,
        map_y,
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT,
    )
    return warped


def apply_temporal_smoothing(
    frames,
    alpha: float = 0.18,
    adaptive: bool = True,
    max_alpha: float = 0.30,
):
    np_frames: List[np.ndarray] = pil_to_numpy(frames)
    if len(np_frames) <= 1:
        return frames

    smoothed = [np_frames[0]]
    for idx in range(1, len(np_frames)):
        previous = smoothed[-1]
        current = np_frames[idx]
        warped_prev = _warp_previous_frame(previous, current)

        blend_alpha = float(alpha)
        if adaptive:
            prev_gray = cv2.cvtColor(warped_prev, cv2.COLOR_RGB2GRAY)
            curr_gray = cv2.cvtColor(current, cv2.COLOR_RGB2GRAY)
            similarity = ssim(prev_gray, curr_gray, data_range=255)
            blend_alpha = min(max_alpha, max(0.08, alpha + (similarity - 0.6) * 0.15))

        blended = cv2.addWeighted(current, 1.0 - blend_alpha, warped_prev, blend_alpha, 0.0)
        smoothed.append(blended.astype(np.uint8))

    return numpy_to_pil(smoothed)

from __future__ import annotations

from typing import Iterable, List

import cv2
import numpy as np
from PIL import Image
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim

from src.utils.video import pil_to_numpy


def compute_temporal_consistency_metrics(frames: Iterable[Image.Image], compute_lpips: bool = True, lpips_resize: int = 256) -> dict:
    arrays: List[np.ndarray] = pil_to_numpy(frames)
    if len(arrays) <= 1:
        return {
            "temporal_ssim_mean": 1.0,
            "temporal_psnr_mean": 99.0,
            "flow_warp_error_mean": 0.0,
            "lpips_temporal_mean": 0.0 if compute_lpips else None,
            "pair_count": 0,
        }

    ssim_values = []
    psnr_values = []
    flow_errors = []

    lpips_values = []
    loss_fn = None
    if compute_lpips:
        try:
            import lpips
            import torch

            loss_fn = lpips.LPIPS(net="alex")
            if torch.cuda.is_available():
                loss_fn = loss_fn.cuda()
        except Exception:
            loss_fn = None

    for i in range(1, len(arrays)):
        prev_rgb = arrays[i - 1]
        curr_rgb = arrays[i]

        prev_gray = cv2.cvtColor(prev_rgb, cv2.COLOR_RGB2GRAY)
        curr_gray = cv2.cvtColor(curr_rgb, cv2.COLOR_RGB2GRAY)

        ssim_values.append(float(ssim(prev_gray, curr_gray, data_range=255)))
        psnr_values.append(float(psnr(prev_gray, curr_gray, data_range=255)))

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
        warped_prev = cv2.remap(prev_gray, map_x, map_y, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        flow_errors.append(float(np.mean(np.abs(warped_prev.astype(np.float32) - curr_gray.astype(np.float32)))))

        if loss_fn is not None:
            import torch

            prev_tensor = torch.from_numpy(prev_rgb).permute(2, 0, 1).float() / 127.5 - 1.0
            curr_tensor = torch.from_numpy(curr_rgb).permute(2, 0, 1).float() / 127.5 - 1.0
            prev_tensor = torch.nn.functional.interpolate(prev_tensor.unsqueeze(0), size=(lpips_resize, lpips_resize), mode="bilinear", align_corners=False)
            curr_tensor = torch.nn.functional.interpolate(curr_tensor.unsqueeze(0), size=(lpips_resize, lpips_resize), mode="bilinear", align_corners=False)
            if torch.cuda.is_available():
                prev_tensor = prev_tensor.cuda()
                curr_tensor = curr_tensor.cuda()
            with torch.no_grad():
                lpips_values.append(float(loss_fn(prev_tensor, curr_tensor).item()))

    return {
        "temporal_ssim_mean": float(np.mean(ssim_values)),
        "temporal_psnr_mean": float(np.mean(psnr_values)),
        "flow_warp_error_mean": float(np.mean(flow_errors)),
        "lpips_temporal_mean": float(np.mean(lpips_values)) if lpips_values else None,
        "pair_count": len(ssim_values),
    }

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
from PIL import Image

from src.utils.video import pil_to_numpy


@dataclass
class ClipMetricsResult:
    clip_similarity_mean: float
    clip_similarity_std: float
    sampled_frame_count: int


class ClipSimilarityScorer:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.torch = torch
        self.model = CLIPModel.from_pretrained(model_id).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_id)

    def score(self, prompt: str, frames: Iterable[Image.Image]) -> ClipMetricsResult:
        frames_list: List[np.ndarray] = pil_to_numpy(frames)
        if len(frames_list) == 0:
            return ClipMetricsResult(0.0, 0.0, 0)

        sims = []
        for frame in frames_list:
            image = Image.fromarray(frame)
            inputs = self.processor(text=[prompt], images=image, return_tensors="pt", padding=True).to(self.device)
            with self.torch.no_grad():
                outputs = self.model(**inputs)
                image_embeds = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
                text_embeds = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
                similarity = (image_embeds @ text_embeds.T).item()
            sims.append(float(similarity))

        return ClipMetricsResult(
            clip_similarity_mean=float(np.mean(sims)),
            clip_similarity_std=float(np.std(sims)),
            sampled_frame_count=len(sims),
        )

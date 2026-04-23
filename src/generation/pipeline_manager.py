from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from src.core.logging_utils import get_logger
from src.generation.scheduler_utils import apply_scheduler
from src.utils.device import detect_device

LOGGER = get_logger(__name__)


@dataclass
class GenerationRequest:
    prompt: str
    negative_prompt: str
    seed: int
    num_frames: int
    num_inference_steps: int
    guidance_scale: float
    width: Optional[int] = None
    height: Optional[int] = None


class VideoGenerationPipeline:
    def __init__(self, config: dict):
        self.config = config
        self.pipe = None
        self.device, self.has_cuda = detect_device()

    def load(self):
        if self.pipe is not None:
            return self.pipe

        import torch
        from diffusers import DiffusionPipeline

        model_cfg = self.config["model"]
        dtype_name = model_cfg.get("dtype", "float16")
        dtype = getattr(torch, dtype_name)

        LOGGER.info("Loading pipeline: %s", model_cfg["model_id"])
        kwargs = {
            "torch_dtype": dtype,
        }
        if model_cfg.get("variant"):
            kwargs["variant"] = model_cfg["variant"]

        pipe = DiffusionPipeline.from_pretrained(model_cfg["model_id"], **kwargs)
        pipe = apply_scheduler(pipe, model_cfg.get("scheduler", "default"))

        if hasattr(pipe, "enable_vae_slicing") and model_cfg.get("enable_vae_slicing", True):
            pipe.enable_vae_slicing()

        if hasattr(pipe, "enable_model_cpu_offload") and self.has_cuda and model_cfg.get("enable_model_cpu_offload", True):
            pipe.enable_model_cpu_offload()
        elif self.has_cuda:
            pipe = pipe.to("cuda")
        else:
            pipe = pipe.to("cpu")

        if hasattr(pipe, "unet") and hasattr(pipe.unet, "enable_forward_chunking") and model_cfg.get("enable_forward_chunking", True):
            try:
                pipe.unet.enable_forward_chunking(chunk_size=1, dim=1)
            except Exception as exc:
                LOGGER.warning("Forward chunking could not be enabled: %s", exc)

        self.pipe = pipe
        return self.pipe

    def generate(self, request: GenerationRequest):
        import torch

        pipe = self.load()

        generator_device = "cuda" if self.has_cuda else "cpu"
        generator = torch.Generator(device=generator_device).manual_seed(int(request.seed))

        generation_kwargs = {
            "prompt": request.prompt,
            "negative_prompt": request.negative_prompt,
            "num_frames": int(request.num_frames),
            "num_inference_steps": int(request.num_inference_steps),
            "guidance_scale": float(request.guidance_scale),
            "generator": generator,
        }
        if request.width is not None:
            generation_kwargs["width"] = int(request.width)
        if request.height is not None:
            generation_kwargs["height"] = int(request.height)

        LOGGER.info(
            "Generating video | seed=%s | frames=%s | steps=%s | guidance=%.2f",
            request.seed,
            request.num_frames,
            request.num_inference_steps,
            request.guidance_scale,
        )
        output = pipe(**generation_kwargs)
        frames = output.frames[0]

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return frames

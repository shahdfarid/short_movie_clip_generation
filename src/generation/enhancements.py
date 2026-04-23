from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Tuple

from src.evaluation.clip_metrics import ClipSimilarityScorer
from src.generation.pipeline_manager import GenerationRequest, VideoGenerationPipeline
from src.generation.postprocess import apply_temporal_smoothing
from src.utils.prompting import PromptBuildResult, build_prompt


@dataclass
class CandidateResult:
    seed: int
    guidance_scale: float
    clip_similarity_mean: float
    clip_similarity_std: float
    frames: list


def generate_baseline_frames(
    engine: VideoGenerationPipeline,
    prompt: str,
    negative_prompt: str,
    seed: int,
    config: dict,
):
    model_cfg = config["model"]
    request = GenerationRequest(
        prompt=prompt,
        negative_prompt=negative_prompt,
        seed=seed,
        num_frames=model_cfg["num_frames"],
        num_inference_steps=model_cfg["num_inference_steps"],
        guidance_scale=model_cfg["guidance_scale"],
        width=model_cfg.get("width"),
        height=model_cfg.get("height"),
    )
    return engine.generate(request)


def apply_temporal_enhancement(frames, config: dict):
    smoothing_cfg = config["enhancements"]["temporal_smoothing"]
    return apply_temporal_smoothing(
        frames,
        alpha=smoothing_cfg.get("alpha", 0.18),
        adaptive=smoothing_cfg.get("adaptive", True),
        max_alpha=smoothing_cfg.get("max_alpha", 0.30),
    )


def select_best_semantic_candidate(
    engine: VideoGenerationPipeline,
    prompt: str,
    config: dict,
    base_seed: int,
) -> Tuple[list, dict, List[dict]]:
    semantic_cfg = config["enhancements"]["semantic_alignment"]
    prompt_build: PromptBuildResult = build_prompt(
        prompt=prompt,
        prompt_suffix=semantic_cfg["prompt_suffix"],
        negative_prompt=config["model"]["negative_prompt"],
        preserve_original_prompt=semantic_cfg.get("preserve_original_prompt", True),
    )

    scorer = ClipSimilarityScorer(config["evaluation"]["clip_model_id"])
    candidates: List[CandidateResult] = []

    candidate_count = int(semantic_cfg.get("num_candidates", 2))
    guidance_candidates = semantic_cfg.get("guidance_scale_candidates", [config["model"]["guidance_scale"]])

    for idx in range(candidate_count):
        seed = base_seed + idx
        guidance_scale = float(guidance_candidates[idx % len(guidance_candidates)])

        request = GenerationRequest(
            prompt=prompt_build.final_prompt,
            negative_prompt=prompt_build.negative_prompt,
            seed=seed,
            num_frames=config["model"]["num_frames"],
            num_inference_steps=config["model"]["num_inference_steps"],
            guidance_scale=guidance_scale,
            width=config["model"].get("width"),
            height=config["model"].get("height"),
        )
        frames = engine.generate(request)
        sample_stride = max(1, int(config["runtime"].get("sample_every_n_frames_for_metrics", 2)))
        sampled_frames = frames[::sample_stride]
        clip_scores = scorer.score(prompt_build.original_prompt, sampled_frames)

        candidates.append(
            CandidateResult(
                seed=seed,
                guidance_scale=guidance_scale,
                clip_similarity_mean=clip_scores.clip_similarity_mean,
                clip_similarity_std=clip_scores.clip_similarity_std,
                frames=frames,
            )
        )

    ranked = sorted(candidates, key=lambda item: item.clip_similarity_mean, reverse=True)
    best = ranked[0]
    details = {
        "original_prompt": prompt_build.original_prompt,
        "final_prompt": prompt_build.final_prompt,
        "negative_prompt": prompt_build.negative_prompt,
        "selection_notes": prompt_build.notes,
        "selected_candidate_seed": best.seed,
        "selected_guidance_scale": best.guidance_scale,
    }
    ranking_payload = [
        {
            "seed": item.seed,
            "guidance_scale": item.guidance_scale,
            "clip_similarity_mean": item.clip_similarity_mean,
            "clip_similarity_std": item.clip_similarity_std,
        }
        for item in ranked
    ]
    return best.frames, details, ranking_payload

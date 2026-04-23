from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime
from pathlib import Path

from src.core.config import load_config, save_yaml
from src.core.logging_utils import get_logger
from src.core.paths import resolve_output_root
from src.evaluation.aggregator import collect_metrics_from_variant_dirs
from src.evaluation.clip_metrics import ClipSimilarityScorer
from src.evaluation.temporal_metrics import compute_temporal_consistency_metrics
from src.generation.enhancements import (
    apply_temporal_enhancement,
    generate_baseline_frames,
    select_best_semantic_candidate,
)
from src.generation.pipeline_manager import VideoGenerationPipeline
from src.utils.io import ensure_dir, write_json
from src.utils.video import save_frames, write_video

LOGGER = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(description="Run baseline vs enhancements ablation.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def evaluate_and_save_variant(variant_dir: Path, variant_name: str, prompt: str, seed: int, frames, config: dict, extra_metadata: dict | None = None):
    ensure_dir(variant_dir)
    ensure_dir(variant_dir / "frames")

    fps = int(config["runtime"]["fps"])
    video_path = write_video(frames, variant_dir / "video.mp4", fps=fps)
    if config["runtime"].get("save_frames", True):
        save_frames(frames, variant_dir / "frames")

    clip_scorer = ClipSimilarityScorer(config["evaluation"]["clip_model_id"])
    sample_stride = max(1, int(config["runtime"].get("sample_every_n_frames_for_metrics", 2)))
    clip_metrics = clip_scorer.score(prompt, frames[::sample_stride])
    temporal_metrics = compute_temporal_consistency_metrics(
        frames,
        compute_lpips=bool(config["evaluation"].get("compute_lpips", True)),
        lpips_resize=int(config["evaluation"].get("lpips_resize", 256)),
    )
    metrics = {
        "clip_similarity_mean": clip_metrics.clip_similarity_mean,
        "clip_similarity_std": clip_metrics.clip_similarity_std,
        "sampled_frame_count": clip_metrics.sampled_frame_count,
        **temporal_metrics,
    }

    metadata = {
        "variant": variant_name,
        "prompt": prompt,
        "seed": seed,
        "video_path": str(video_path),
    }
    if extra_metadata:
        metadata.update(extra_metadata)

    write_json(metadata, variant_dir / "metadata.json")
    write_json(metrics, variant_dir / "metrics.json")
    return variant_dir


def main():
    args = parse_args()
    config = load_config(args.config)
    base_seed = int(args.seed if args.seed is not None else config["runtime"]["seed"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_root = Path(args.output_dir) if args.output_dir else resolve_output_root(config) / "experiments" / f"{timestamp}_ablation"
    ensure_dir(experiment_root)
    save_yaml(config, experiment_root / "resolved_config.yaml")

    engine = VideoGenerationPipeline(config)
    prompt = args.prompt

    LOGGER.info("Running baseline generation.")
    baseline_frames = generate_baseline_frames(engine, prompt, config["model"]["negative_prompt"], base_seed, config)
    baseline_dir = evaluate_and_save_variant(experiment_root / "baseline", "baseline", prompt, base_seed, baseline_frames, config)

    LOGGER.info("Running enhancement A: temporal smoothing.")
    enhancement_a_frames = apply_temporal_enhancement(baseline_frames, config)
    enhancement_a_dir = evaluate_and_save_variant(experiment_root / "enhancement_a", "enhancement_a", prompt, base_seed, enhancement_a_frames, config)

    LOGGER.info("Running enhancement B: semantic candidate selection.")
    enhancement_b_frames, prompt_details, candidate_ranking = select_best_semantic_candidate(engine, prompt, config, base_seed)
    enhancement_b_seed = prompt_details["selected_candidate_seed"]
    enhancement_b_dir = evaluate_and_save_variant(
        experiment_root / "enhancement_b",
        "enhancement_b",
        prompt,
        enhancement_b_seed,
        enhancement_b_frames,
        config,
        extra_metadata={"selected_candidate_seed": enhancement_b_seed},
    )
    write_json(prompt_details, Path(enhancement_b_dir) / "prompt_details.json")
    write_json({"candidates": candidate_ranking}, Path(enhancement_b_dir) / "candidate_ranking.json")

    LOGGER.info("Running combined enhancement.")
    combined_frames = apply_temporal_enhancement(enhancement_b_frames, config)
    combined_dir = evaluate_and_save_variant(
        experiment_root / "combined",
        "combined",
        prompt,
        enhancement_b_seed,
        combined_frames,
        config,
        extra_metadata={"selected_candidate_seed": enhancement_b_seed},
    )
    write_json(prompt_details, Path(combined_dir) / "prompt_details.json")
    write_json({"candidates": candidate_ranking}, Path(combined_dir) / "candidate_ranking.json")

    summary_df = collect_metrics_from_variant_dirs(
        [baseline_dir, enhancement_a_dir, enhancement_b_dir, combined_dir],
        experiment_root / "summary.csv",
    )
    if not summary_df.empty:
        summary_df.to_json(experiment_root / "summary.json", orient="records", indent=2)

    LOGGER.info("Ablation complete. Results saved to: %s", experiment_root)


if __name__ == "__main__":
    main()

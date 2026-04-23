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
    parser = argparse.ArgumentParser(description="Generate a short movie clip from text.")
    parser.add_argument("--config", default="configs/default.yaml", help="Path to YAML config.")
    parser.add_argument("--prompt", required=True, help="Prompt to render.")
    parser.add_argument(
        "--mode",
        default="baseline",
        choices=["baseline", "enhancement_a", "enhancement_b", "combined"],
        help="Generation mode.",
    )
    parser.add_argument("--seed", type=int, default=None, help="Override seed.")
    parser.add_argument("--output-dir", default=None, help="Optional explicit output directory.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    base_seed = int(args.seed if args.seed is not None else config["runtime"]["seed"])

    engine = VideoGenerationPipeline(config)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    variant_name = args.mode
    default_root = resolve_output_root(config) / "single_runs" / f"{timestamp}_{variant_name}"
    run_dir = Path(args.output_dir) if args.output_dir else default_root
    ensure_dir(run_dir)
    ensure_dir(run_dir / "frames")

    prompt = args.prompt
    selected_candidate_seed = None
    candidate_ranking = None
    prompt_details = None

    if args.mode == "baseline":
        frames = generate_baseline_frames(engine, prompt, config["model"]["negative_prompt"], base_seed, config)

    elif args.mode == "enhancement_a":
        baseline_frames = generate_baseline_frames(engine, prompt, config["model"]["negative_prompt"], base_seed, config)
        frames = apply_temporal_enhancement(baseline_frames, config)

    elif args.mode == "enhancement_b":
        frames, prompt_details, candidate_ranking = select_best_semantic_candidate(engine, prompt, config, base_seed)
        selected_candidate_seed = prompt_details["selected_candidate_seed"]

    elif args.mode == "combined":
        candidate_frames, prompt_details, candidate_ranking = select_best_semantic_candidate(engine, prompt, config, base_seed)
        selected_candidate_seed = prompt_details["selected_candidate_seed"]
        frames = apply_temporal_enhancement(candidate_frames, config)

    else:
        raise ValueError(f"Unsupported mode: {args.mode}")

    fps = int(config["runtime"]["fps"])
    sample_stride = max(1, int(config["runtime"].get("sample_every_n_frames_for_metrics", 2)))
    sampled_frames = frames[::sample_stride]

    clip_scorer = ClipSimilarityScorer(config["evaluation"]["clip_model_id"])
    clip_metrics = clip_scorer.score(prompt, sampled_frames)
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

    video_path = write_video(frames, run_dir / "video.mp4", fps=fps)
    if config["runtime"].get("save_frames", True):
        save_frames(frames, run_dir / "frames")

    metadata = {
        "variant": variant_name,
        "prompt": prompt,
        "seed": base_seed,
        "selected_candidate_seed": selected_candidate_seed,
        "video_path": str(video_path),
        "mode": args.mode,
        "frame_count": len(frames),
        "fps": fps,
    }

    write_json(metadata, run_dir / "metadata.json")
    write_json(metrics, run_dir / "metrics.json")
    if prompt_details is not None:
        write_json(prompt_details, run_dir / "prompt_details.json")
    if candidate_ranking is not None:
        write_json({"candidates": candidate_ranking}, run_dir / "candidate_ranking.json")
    save_yaml(config, run_dir / "resolved_config.yaml")

    LOGGER.info("Generation complete. Output saved to: %s", run_dir)


if __name__ == "__main__":
    main()

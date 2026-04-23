from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import argparse
from pathlib import Path

from PIL import Image

from src.core.config import load_config
from src.evaluation.clip_metrics import ClipSimilarityScorer
from src.evaluation.temporal_metrics import compute_temporal_consistency_metrics
from src.utils.io import read_json, write_json


def parse_args():
    parser = argparse.ArgumentParser(description="Recompute metrics for an existing run directory.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    run_dir = Path(args.run_dir)

    frames_dir = run_dir / "frames"
    frame_paths = sorted(frames_dir.glob("*.png"))
    if not frame_paths:
        raise FileNotFoundError(f"No frames were found in: {frames_dir}")

    frames = [Image.open(path).convert("RGB") for path in frame_paths]
    metadata = read_json(run_dir / "metadata.json")
    prompt = metadata["prompt"]

    clip_scorer = ClipSimilarityScorer(config["evaluation"]["clip_model_id"])
    stride = max(1, int(config["runtime"].get("sample_every_n_frames_for_metrics", 2)))
    clip_metrics = clip_scorer.score(prompt, frames[::stride])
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
    write_json(metrics, run_dir / "metrics.json")
    print(f"Metrics updated in: {run_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()

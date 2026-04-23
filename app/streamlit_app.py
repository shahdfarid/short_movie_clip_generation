from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.core.config import load_config
from src.core.paths import resolve_output_root
from src.utils.device import detect_device
from src.utils.io import read_json


st.set_page_config(
    page_title="Short Movie Clip Generation Demo",
    layout="wide",
)


def list_experiments(output_root: Path):
    experiments_dir = output_root / "experiments"
    if not experiments_dir.exists():
        return []
    return sorted([path for path in experiments_dir.iterdir() if path.is_dir()], reverse=True)


def list_single_runs(output_root: Path):
    single_runs_dir = output_root / "single_runs"
    if not single_runs_dir.exists():
        return []
    return sorted([path for path in single_runs_dir.iterdir() if path.is_dir()], reverse=True)


def render_video_card(run_dir: Path):
    st.subheader(run_dir.name)
    metadata_path = run_dir / "metadata.json"
    metrics_path = run_dir / "metrics.json"
    video_path = run_dir / "video.mp4"

    if metadata_path.exists():
        metadata = read_json(metadata_path)
        st.markdown(f"**Variant:** {metadata.get('variant', 'unknown')}")
        st.markdown(f"**Prompt:** {metadata.get('prompt', '')}")
        st.markdown(f"**Seed:** {metadata.get('seed', '')}")
        if metadata.get("selected_candidate_seed") is not None:
            st.markdown(f"**Selected candidate seed:** {metadata.get('selected_candidate_seed')}")

    if video_path.exists():
        st.video(str(video_path))

    if metrics_path.exists():
        metrics = read_json(metrics_path)
        metrics_df = pd.DataFrame([metrics]).T.reset_index()
        metrics_df.columns = ["Metric", "Value"]
        st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    prompt_details_path = run_dir / "prompt_details.json"
    if prompt_details_path.exists():
        with st.expander("Prompt details"):
            st.json(read_json(prompt_details_path))

    ranking_path = run_dir / "candidate_ranking.json"
    if ranking_path.exists():
        with st.expander("Candidate ranking"):
            payload = read_json(ranking_path)
            st.dataframe(pd.DataFrame(payload.get("candidates", [])), use_container_width=True, hide_index=True)


def run_generation(mode: str, prompt: str, config_path: Path, seed: int | None):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "generate.py"),
        "--config",
        str(config_path),
        "--prompt",
        prompt,
        "--mode",
        mode,
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return completed


def run_ablation(prompt: str, config_path: Path, seed: int | None):
    cmd = [
        sys.executable,
        str(ROOT / "scripts" / "run_ablation.py"),
        "--config",
        str(config_path),
        "--prompt",
        prompt,
    ]
    if seed is not None:
        cmd.extend(["--seed", str(seed)])

    completed = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    return completed


config_path = ROOT / "configs" / "default.yaml"
config = load_config(config_path)
output_root = resolve_output_root(config)
device, has_cuda = detect_device()

st.title("Short Movie Clip Generation Demo")
st.caption("Inference-focused text-to-video pipeline with baseline and enhancement ablations.")

with st.sidebar:
    st.header("Environment")
    st.write(f"Project root: `{ROOT}`")
    st.write(f"Output root: `{output_root}`")
    st.write(f"Detected device: `{device}`")
    if has_cuda:
        st.success("CUDA GPU detected. Generation can run in this environment.")
    else:
        st.info("No CUDA GPU detected. Browse mode is fully supported. Use Colab for generation.")

tabs = st.tabs(["Overview", "Generate", "Browse Single Runs", "Browse Experiments", "Execution Guide"])

with tabs[0]:
    st.subheader("Configured baseline")
    st.json(
        {
            "theme": config["project"]["theme"],
            "model_id": config["model"]["model_id"],
            "scheduler": config["model"]["scheduler"],
            "num_frames": config["model"]["num_frames"],
            "num_inference_steps": config["model"]["num_inference_steps"],
            "guidance_scale": config["model"]["guidance_scale"],
        }
    )
    st.markdown(
        """
        This demo is designed around a practical hybrid workflow:
        local VS Code for development, Google Colab for GPU inference, and GitHub for code synchronization.
        The app supports two modes:
        1. generation mode when a CUDA GPU is available
        2. browse mode for inspecting videos and ablation results generated elsewhere
        """
    )

with tabs[1]:
    st.subheader("Generate a clip")
    prompt = st.text_area(
        "Prompt",
        value="A fox runs through a snowy forest at dawn while the camera follows from a low angle.",
        height=100,
    )
    mode = st.selectbox("Generation mode", ["baseline", "enhancement_a", "enhancement_b", "combined"])
    seed_value = st.number_input("Seed", min_value=0, max_value=999999, value=int(config["runtime"]["seed"]))

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Run single generation", use_container_width=True):
            if not has_cuda:
                st.error("CUDA GPU is not available in this environment. Run generation in Colab or on a GPU machine.")
            else:
                with st.spinner("Generating video. This may take several minutes."):
                    result = run_generation(mode, prompt, config_path, int(seed_value))
                if result.returncode == 0:
                    st.success("Generation completed. Refresh the browse tab to inspect outputs.")
                else:
                    st.error("Generation failed.")
                    st.code(result.stdout + "\n" + result.stderr)

    with col2:
        if st.button("Run full ablation", use_container_width=True):
            if not has_cuda:
                st.error("CUDA GPU is not available in this environment. Run ablation in Colab or on a GPU machine.")
            else:
                with st.spinner("Running ablation experiment. This may take longer than a single generation."):
                    result = run_ablation(prompt, config_path, int(seed_value))
                if result.returncode == 0:
                    st.success("Ablation completed. Refresh the experiment browser to inspect outputs.")
                else:
                    st.error("Ablation failed.")
                    st.code(result.stdout + "\n" + result.stderr)

with tabs[2]:
    st.subheader("Browse single runs")
    runs = list_single_runs(output_root)
    if not runs:
        st.info("No single runs found yet.")
    else:
        selected_run = st.selectbox("Select a run", runs, format_func=lambda p: p.name)
        render_video_card(selected_run)

with tabs[3]:
    st.subheader("Browse ablation experiments")
    experiments = list_experiments(output_root)
    if not experiments:
        st.info("No experiments found yet.")
    else:
        selected_experiment = st.selectbox("Select an experiment", experiments, format_func=lambda p: p.name)
        summary_path = selected_experiment / "summary.csv"
        if summary_path.exists():
            st.markdown("**Summary metrics**")
            summary_df = pd.read_csv(summary_path)
            st.dataframe(summary_df, use_container_width=True, hide_index=True)

        variant_dirs = [p for p in selected_experiment.iterdir() if p.is_dir()]
        for variant_dir in sorted(variant_dirs):
            if (variant_dir / "video.mp4").exists():
                st.divider()
                render_video_card(variant_dir)

with tabs[4]:
    st.subheader("Execution guide")
    st.markdown(
        """
        1. Edit code locally in VS Code.
        2. Push changes to GitHub.
        3. Open the Colab notebook in `notebooks/colab_inference_demo.ipynb`.
        4. Clone the repository in Colab and install `requirements_colab.txt`.
        5. Run generation or ablation on the GPU.
        6. Download the produced `outputs/` folder or copy selected experiment folders back to the local repo.
        7. Run this Streamlit app locally to inspect the results.

        On a CPU-only local machine, this app is mainly a demo and analysis browser.
        """
    )

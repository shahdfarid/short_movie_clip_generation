# Short Movie Clip Generation

## Overview

This repository implements an inference-focused text-to-video project designed for a hybrid workflow:

- **VS Code on Windows** for development
- **Google Colab** for GPU-based text-to-video generation
- **GitHub** for code synchronization
- **Streamlit** as the demo and analysis layer

The solution is structured around a practical baseline and two meaningful inference-time enhancements:

- **Baseline**: pretrained text-to-video diffusion inference
- **Enhancement A**: temporal coherence improvement through optical-flow-guided temporal smoothing
- **Enhancement B**: semantic alignment improvement through structured prompt enhancement plus CLIP-based candidate selection
- **Combined**: Enhancement B followed by Enhancement A

This design lets you demonstrate a full ablation pipeline without training a video diffusion model from scratch.

---

## Why this baseline

The default baseline model is:

- `damo-vilab/text-to-video-ms-1.7b`

This is a practical default because it is easy to use with the Diffusers API, works with CPU offloading and VAE slicing, and is much more realistic for Colab-based experimentation than heavier recent video models.

You can later replace the baseline model in `configs/default.yaml` if you decide to move to another Diffusers-compatible text-to-video pipeline.

---

## Repository structure

```text
short_movie_clip_generation/
├── app/
│   └── streamlit_app.py
├── configs/
│   ├── default.yaml
│   └── prompt_library.yaml
├── data/
│   └── prompts/
│       └── sample_prompts.txt
├── notebooks/
│   └── colab_inference_demo.ipynb
├── outputs/
│   └── .gitkeep
├── scripts/
│   ├── evaluate_run.py
│   ├── generate.py
│   ├── run_ablation.py
│   └── verify_environment.py
├── src/
│   ├── core/
│   │   ├── config.py
│   │   ├── logging_utils.py
│   │   └── paths.py
│   ├── evaluation/
│   │   ├── aggregator.py
│   │   ├── clip_metrics.py
│   │   └── temporal_metrics.py
│   ├── generation/
│   │   ├── enhancements.py
│   │   ├── pipeline_manager.py
│   │   ├── postprocess.py
│   │   └── scheduler_utils.py
│   └── utils/
│       ├── device.py
│       ├── io.py
│       ├── prompting.py
│       └── video.py
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements_colab.txt
├── run_streamlit.bat
└── README.md
```

---

## Implemented features

### 1. Baseline generation
The baseline path runs a pretrained text-to-video diffusion model and exports:

- rendered video
- extracted frames
- metadata
- metrics

### 2. Enhancement A: temporal smoothing
This post-processing step improves temporal consistency by:

- estimating optical flow between neighboring frames
- warping the previous frame toward the current frame
- adaptively blending the result to reduce flicker

### 3. Enhancement B: semantic alignment
This step improves prompt alignment by:

- building a stronger prompt with cinematic and coherence descriptors
- generating multiple candidate videos with different seeds and guidance scales
- scoring candidates using CLIP similarity
- selecting the best candidate automatically

### 4. Combined mode
This mode applies semantic candidate selection first and temporal smoothing second.

### 5. Metrics
The current code computes practical metrics suitable for the demo phase:

- **CLIP similarity mean/std**
- **Temporal SSIM mean**
- **Temporal PSNR mean**
- **Flow warp error mean**
- **LPIPS temporal mean** when available

These are sufficient for demo-first iteration. Heavier metrics such as full FVD and Inception Score can be added later if needed for the final paper.

### 6. Streamlit demo
The Streamlit app supports:

- generation when a CUDA GPU is available
- browsing existing single runs
- browsing ablation experiments
- reviewing metrics and candidate rankings
- using the local machine as a demo/inspection layer after Colab generation

---

## Step-by-step execution

## A. Local setup in VS Code on Windows

### 1. Open the repository
Clone or extract the project folder, then open it in VS Code.

### 2. Create a virtual environment
Recommended:

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install local dependencies
```powershell
pip install -r requirements.txt
```

### 4. Verify the local environment
```powershell
python scripts/verify_environment.py
```

Expected behavior on your Windows machine:
- it may detect **CPU only**
- this is fine because generation is intended for Colab GPU
- Streamlit can still browse results locally

### 5. Run the local Streamlit demo
```powershell
streamlit run app/streamlit_app.py
```

Or simply double-click:

```text
run_streamlit.bat
```

---

## B. GitHub sync workflow

### 1. Create a GitHub repository
From your local project folder:

```powershell
git init
git add .
git commit -m "Initial project structure"
git branch -M main
git remote add origin <your-github-repo-url>
git push -u origin main
```

### 2. Continue local editing
Use VS Code as your main development environment. Push updates regularly:

```powershell
git add .
git commit -m "Update pipeline"
git push
```

---

## C. Google Colab setup for generation

### 1. Open the notebook
Use `notebooks/colab_inference_demo.ipynb`.

### 2. Set runtime to GPU
In Colab:
- Runtime
- Change runtime type
- Hardware accelerator: **GPU**

### 3. Clone the repository in Colab
Inside the notebook, clone your GitHub repository.

### 4. Install Colab dependencies
Use:

```bash
pip install -r requirements_colab.txt
```

### 5. Run a single generation
Example CLI command in Colab:

```bash
python scripts/generate.py \
  --config configs/default.yaml \
  --prompt "A fox runs through a snowy forest at dawn while the camera follows from a low angle." \
  --mode combined
```

### 6. Run the full ablation
```bash
python scripts/run_ablation.py \
  --config configs/default.yaml \
  --prompt "A fox runs through a snowy forest at dawn while the camera follows from a low angle."
```

### 7. Bring results back to your local machine
After generation finishes in Colab, download the `outputs/` folder or selected experiment folders and place them inside the local repository.

Then run Streamlit locally and inspect the results.

---

## Main commands

### Generate a single clip
```bash
python scripts/generate.py \
  --config configs/default.yaml \
  --prompt "A lone astronaut walks across a windy red desert as dust swirls around the suit." \
  --mode baseline
```

### Generate with temporal enhancement
```bash
python scripts/generate.py \
  --config configs/default.yaml \
  --prompt "A lone astronaut walks across a windy red desert as dust swirls around the suit." \
  --mode enhancement_a
```

### Generate with semantic enhancement
```bash
python scripts/generate.py \
  --config configs/default.yaml \
  --prompt "A lone astronaut walks across a windy red desert as dust swirls around the suit." \
  --mode enhancement_b
```

### Generate with combined enhancements
```bash
python scripts/generate.py \
  --config configs/default.yaml \
  --prompt "A lone astronaut walks across a windy red desert as dust swirls around the suit." \
  --mode combined
```

### Run full ablation
```bash
python scripts/run_ablation.py \
  --config configs/default.yaml \
  --prompt "A lone astronaut walks across a windy red desert as dust swirls around the suit."
```

### Recompute metrics for an existing run
```bash
python scripts/evaluate_run.py \
  --config configs/default.yaml \
  --run-dir outputs/single_runs/<run_folder_name>
```

---

## Output layout

### Single run
```text
outputs/single_runs/<timestamp>_<mode>/
├── candidate_ranking.json          # only for enhancement_b / combined
├── frames/
├── metadata.json
├── metrics.json
├── prompt_details.json             # only for enhancement_b / combined
├── resolved_config.yaml
└── video.mp4
```

### Ablation experiment
```text
outputs/experiments/<timestamp>_ablation/
├── baseline/
├── enhancement_a/
├── enhancement_b/
├── combined/
├── resolved_config.yaml
├── summary.csv
└── summary.json
```

---

## Config file notes

The main configuration file is:

```text
configs/default.yaml
```

Important fields:

- `model.model_id`: baseline model
- `model.scheduler`: diffusion scheduler
- `model.num_frames`: video length in frames
- `model.num_inference_steps`: denoising steps
- `model.guidance_scale`: CFG scale
- `enhancements.temporal_smoothing`: smoothing settings
- `enhancements.semantic_alignment`: candidate count and prompt suffix
- `evaluation`: metrics settings

You can edit this file to tune quality, runtime, and output length.

---

## Edge cases handled

The code is designed to fail clearly and predictably in common scenarios:

1. **No CUDA GPU available**
   - generation should be run in Colab
   - Streamlit still works in browse mode

2. **Missing output folders**
   - Streamlit shows informative messages instead of crashing

3. **Missing frames or metrics**
   - evaluation scripts raise clear file-not-found errors

4. **Single-frame or empty-frame edge cases**
   - temporal metrics return safe defaults

5. **Unavailable LPIPS environment**
   - LPIPS is attempted, but the code continues even if it is unavailable

6. **Scheduler mismatch**
   - unsupported scheduler names raise explicit errors

7. **Prompt empty**
   - prompt builder raises a validation error

---

## Suggested next phase

Once the code and demo are stable, the next step should be:

1. lock the theme
2. choose a fixed prompt set for evaluation
3. run several ablation experiments
4. export quantitative tables
5. prepare the paper sections:
   - background and math
   - architecture
   - weakness analysis
   - proposed enhancements
   - experiments and discussion

---

## Recommended practical workflow

Use this sequence every time:

1. edit locally in VS Code
2. commit and push to GitHub
3. pull in Colab
4. run generation and ablation on the GPU
5. download `outputs/`
6. inspect results locally in Streamlit
7. iterate on configs and enhancements

That gives you a clean, repeatable workflow that matches your Windows + Colab setup.

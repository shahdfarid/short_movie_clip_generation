from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import platform
import sys

from src.utils.device import detect_device


def main():
    device, has_cuda = detect_device()
    print("Python:", sys.version.replace("\n", " "))
    print("Platform:", platform.platform())
    print("Detected device:", device)
    if has_cuda:
        try:
            import torch

            print("CUDA available:", torch.cuda.is_available())
            print("GPU count:", torch.cuda.device_count())
            print("GPU name:", torch.cuda.get_device_name(0))
        except Exception as exc:
            print("Torch CUDA inspection failed:", exc)
    else:
        print("No CUDA GPU detected. This is expected on local Windows if you use Colab for generation.")
        print("You can still run Streamlit locally in browse mode after copying generated outputs back to the repo.")


if __name__ == "__main__":
    main()

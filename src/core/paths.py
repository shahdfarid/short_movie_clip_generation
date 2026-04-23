from __future__ import annotations

from pathlib import Path


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def resolve_output_root(config: dict) -> Path:
    root = project_root()
    output_root = config["project"].get("output_root", "outputs")
    return (root / output_root).resolve()

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd

from src.utils.io import read_json, write_csv


def collect_metrics_from_variant_dirs(variant_dirs: Iterable[str | Path], output_csv: str | Path) -> pd.DataFrame:
    rows = []
    for variant_dir in variant_dirs:
        variant_dir = Path(variant_dir)
        metrics_path = variant_dir / "metrics.json"
        metadata_path = variant_dir / "metadata.json"
        if not metrics_path.exists() or not metadata_path.exists():
            continue
        metrics = read_json(metrics_path)
        metadata = read_json(metadata_path)
        rows.append(
            {
                "variant": metadata.get("variant"),
                "prompt": metadata.get("prompt"),
                "seed": metadata.get("seed"),
                "selected_candidate_seed": metadata.get("selected_candidate_seed"),
                **metrics,
            }
        )

    df = pd.DataFrame(rows)
    if not df.empty:
        write_csv(df, output_csv)
    return df

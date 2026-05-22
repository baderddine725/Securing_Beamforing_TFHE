from __future__ import annotations
from pathlib import Path
from typing import Any
import pandas as pd
from securebf.core.io import ensure_dir


def aggregate_results(results_dir: str | Path = 'results') -> pd.DataFrame:
    results_dir = Path(results_dir); rows: list[dict[str, Any]] = []
    for exp in ['synthetic_mrt', 'deepmimo_tree']:
        metrics_path = results_dir / exp / 'metrics.csv'
        if metrics_path.exists(): rows.append(pd.read_csv(metrics_path).iloc[0].to_dict())
    summary_dir = ensure_dir(results_dir / 'summary'); out = pd.DataFrame(rows); out.to_csv(summary_dir / 'global_metrics.csv', index=False); return out

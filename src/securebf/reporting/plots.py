from __future__ import annotations
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
from securebf.core.io import ensure_dir


def generate_basic_summary_plots(results_dir: str | Path = 'results') -> list[Path]:
    results_dir = Path(results_dir); summary_dir = ensure_dir(results_dir / 'summary' / 'plots'); created: list[Path] = []
    global_metrics = results_dir / 'summary' / 'global_metrics.csv'
    if not global_metrics.exists(): return created
    df = pd.read_csv(global_metrics)
    if 'experiment' not in df.columns: return created
    for candidate in ['mean_latency_sec_per_sample', 'mean_fhe_latency_sec_per_sample']:
        if candidate in df.columns:
            plt.figure(); plt.bar(df['experiment'].astype(str), df[candidate].fillna(0.0)); plt.ylabel('Latency (s/sample)'); plt.xlabel('Experiment'); plt.title('FHE latency summary')
            path = summary_dir / 'latency_summary.png'; plt.tight_layout(); plt.savefig(path); plt.close(); created.append(path); break
    return created

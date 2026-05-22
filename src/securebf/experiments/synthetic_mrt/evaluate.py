from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from securebf.core.io import ensure_dir, load_json, load_numpy, save_json, save_metrics_csv
from securebf.wireless.metrics import mrt_beamforming_gain, mse


def run_evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'
    results_dir = Path(cfg['project']['results_dir']) / cfg['paths']['results_subdir']; ensure_dir(results_dir)
    h_real = load_numpy(data_dir / 'H_real.npy'); h_imag = load_numpy(data_dir / 'H_imag.npy')
    h_real_int = load_numpy(data_dir / 'H_real_int.npy'); h_imag_int = load_numpy(data_dir / 'H_imag_int.npy')
    plain = np.load(results_dir / 'plaintext_outputs.npz'); fhe = np.load(results_dir / 'fhe_outputs.npz')
    n = fhe['w_real'].shape[0]
    w_real_plain = plain['w_real'][:n]; w_imag_plain = plain['w_imag'][:n]
    w_real_fhe = fhe['w_real']; w_imag_fhe = fhe['w_imag']
    gain_plain = mrt_beamforming_gain(h_real[:n], h_imag[:n], w_real_plain, w_imag_plain)
    gain_fhe = mrt_beamforming_gain(h_real[:n], h_imag[:n], w_real_fhe, w_imag_fhe)
    metrics = {
        'experiment': 'synthetic_mrt', 'n_samples_evaluated': int(n), 'n_antennas': int(h_real.shape[1]),
        'integer_real_exact': int(np.array_equal(fhe['w_real_int'], h_real_int[:n])),
        'integer_imag_exact': int(np.array_equal(fhe['w_imag_int'], -h_imag_int[:n])),
        'mse_real_plain_vs_fhe': mse(w_real_plain, w_real_fhe),
        'mse_imag_plain_vs_fhe': mse(w_imag_plain, w_imag_fhe),
        'mean_gain_plain': float(np.mean(gain_plain)), 'mean_gain_fhe': float(np.mean(gain_fhe)),
        'gain_ratio_fhe_plain': float(np.mean(gain_fhe) / (np.mean(gain_plain) + 1e-12)),
    }
    timings_path = results_dir / 'timings.json'
    if timings_path.exists():
        timings = load_json(timings_path); metrics['mean_latency_sec_per_sample'] = float(timings.get('mean_latency_sec_per_sample', 0.0)); metrics['mode'] = timings.get('mode', 'unknown')
    save_metrics_csv(results_dir / 'metrics.csv', metrics); save_json(results_dir / 'metrics.json', metrics)
    return metrics

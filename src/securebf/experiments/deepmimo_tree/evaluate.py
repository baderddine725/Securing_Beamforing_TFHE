from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from sklearn.metrics import accuracy_score
from securebf.core.io import ensure_dir, load_json, load_numpy, save_json, save_metrics_csv
from securebf.wireless.metrics import spectral_efficiency_for_labels


def run_evaluate(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'; results_dir = Path(cfg['project']['results_dir']) / cfg['paths']['results_subdir']; ensure_dir(results_dir)
    h_all = load_numpy(data_dir / 'H.npy'); codebook = load_numpy(data_dir / 'codebook.npy'); y_test = load_numpy(data_dir / 'y_test.npy'); idx_test = load_numpy(data_dir / 'idx_test.npy')
    pred_plain = load_numpy(results_dir / 'predictions_plain.npy'); pred_fhe = load_numpy(results_dir / 'predictions_fhe.npy') if (results_dir / 'predictions_fhe.npy').exists() else pred_plain[:int(cfg['fhe'].get('run_samples', 10))]
    h_test = h_all[idx_test]; snr_db = float(cfg['evaluation'].get('snr_db', 10.0))
    se_optimal = spectral_efficiency_for_labels(h_test, codebook, y_test, snr_db); se_plain = spectral_efficiency_for_labels(h_test, codebook, pred_plain, snr_db)
    n_fhe = pred_fhe.shape[0]; se_fhe = spectral_efficiency_for_labels(h_test[:n_fhe], codebook, pred_fhe, snr_db)
    metrics = {'experiment': 'deepmimo_tree', 'n_test': int(y_test.shape[0]), 'n_fhe_samples': int(n_fhe), 'plain_accuracy': float(accuracy_score(y_test, pred_plain)), 'fhe_subset_accuracy': float(accuracy_score(y_test[:n_fhe], pred_fhe)), 'mean_se_optimal': float(np.mean(se_optimal)), 'mean_se_plain': float(np.mean(se_plain)), 'mean_se_fhe_subset': float(np.mean(se_fhe)), 'se_ratio_plain_optimal': float(np.mean(se_plain) / (np.mean(se_optimal) + 1e-12)), 'se_ratio_fhe_optimal_subset': float(np.mean(se_fhe) / (np.mean(se_optimal[:n_fhe]) + 1e-12))}
    for p in ['fhe_timings.json', 'train_metrics.json']:
        path = results_dir / p
        if path.exists():
            d = load_json(path)
            for k in ['mean_fhe_latency_sec_per_sample', 'mode', 'top3_accuracy', 'train_accuracy', 'test_accuracy']:
                if k in d: metrics[k] = d[k]
    save_metrics_csv(results_dir / 'metrics.csv', metrics); save_json(results_dir / 'metrics.json', metrics)
    return metrics

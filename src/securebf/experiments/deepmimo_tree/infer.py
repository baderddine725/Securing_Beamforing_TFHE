from __future__ import annotations
import time
from pathlib import Path
from typing import Any
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from securebf.core.io import ensure_dir, load_numpy, save_json, save_numpy
from securebf.fhe.availability import has_concrete_ml
from securebf.fhe.concrete_ml_backend import predict_concrete_model, train_compile_concrete_rf


def run_infer(cfg: dict[str, Any], skip_fhe: bool = False) -> dict[str, Any]:
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'
    results_dir = Path(cfg['project']['results_dir']) / cfg['paths']['results_subdir']; ensure_dir(results_dir)
    x_train = load_numpy(data_dir / 'X_train.npy'); y_train = load_numpy(data_dir / 'y_train.npy'); x_test = load_numpy(data_dir / 'X_test.npy'); y_test = load_numpy(data_dir / 'y_test.npy')
    run_samples = min(int(cfg['fhe'].get('run_samples', 10)), x_test.shape[0]); x_subset = x_test[:run_samples]; y_subset = y_test[:run_samples]
    use_concrete_ml = bool(cfg['fhe'].get('enable_real_fhe', True)) and not skip_fhe and has_concrete_ml()
    timings: dict[str, Any] = {'run_samples': int(run_samples), 'mode': 'concrete_ml' if use_concrete_ml else 'sklearn_fallback'}
    if use_concrete_ml:
        start = time.perf_counter()
        model = train_compile_concrete_rf(x_train, y_train, int(cfg['model']['n_estimators']), int(cfg['model']['max_depth']), cfg['model'].get('max_features', 'sqrt'), int(cfg['quantization'].get('bit_width', 8)), int(cfg['model'].get('random_state', cfg['project']['seed'])))
        timings['compile_total_sec'] = float(time.perf_counter() - start)
        start = time.perf_counter(); pred_sim = predict_concrete_model(model, x_subset, fhe_mode='simulate'); timings['simulate_total_sec'] = float(time.perf_counter() - start)
        pred_fhe, sample_times = [], []
        for i in range(run_samples):
            start = time.perf_counter(); pred = predict_concrete_model(model, x_subset[i:i+1], fhe_mode='execute'); sample_times.append(time.perf_counter() - start); pred_fhe.append(int(pred[0]))
        pred_fhe = np.asarray(pred_fhe, dtype=np.int64); timings['mean_fhe_latency_sec_per_sample'] = float(np.mean(sample_times)) if sample_times else 0.0; timings['total_fhe_latency_sec'] = float(np.sum(sample_times)) if sample_times else 0.0
    else:
        model = joblib.load(results_dir / 'model_sklearn.joblib')
        pred_sim = model.predict(x_subset).astype(np.int64); pred_fhe = pred_sim.copy()
        timings.update({'compile_total_sec': 0.0, 'simulate_total_sec': 0.0, 'mean_fhe_latency_sec_per_sample': 0.0, 'total_fhe_latency_sec': 0.0, 'note': 'Concrete ML unavailable or skipped; sklearn fallback predictions used.'})
    metrics = {'fhe_subset_accuracy': float(accuracy_score(y_subset, pred_fhe)), 'simulate_subset_accuracy': float(accuracy_score(y_subset, pred_sim)), 'run_samples': int(run_samples), 'mode': timings['mode']}
    save_numpy(results_dir / 'predictions_simulate.npy', pred_sim.astype(np.int64)); save_numpy(results_dir / 'predictions_fhe.npy', pred_fhe.astype(np.int64)); save_json(results_dir / 'fhe_timings.json', timings); save_json(results_dir / 'fhe_metrics.json', metrics)
    return {**metrics, **timings}

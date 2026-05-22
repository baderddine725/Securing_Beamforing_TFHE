from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from securebf.core.io import ensure_dir, load_json, load_numpy, save_json, save_npz
from securebf.fhe.availability import has_concrete_fhe
from securebf.fhe.concrete_direct import compile_mrt_circuit, run_integer_simulation, run_mrt_circuit_sample
from securebf.quantization.encoding import decode_symmetric


def run_fhe(cfg: dict[str, Any], skip_fhe: bool = False) -> dict[str, Any]:
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'
    results_dir = Path(cfg['project']['results_dir']) / cfg['paths']['results_subdir']; ensure_dir(results_dir)
    h_real_i = load_numpy(data_dir / 'H_real_int.npy'); h_imag_i = load_numpy(data_dir / 'H_imag_int.npy')
    q_meta = load_json(data_dir / 'metadata.json')['quantization']
    run_samples = min(int(cfg['fhe'].get('run_samples', 10)), h_real_i.shape[0])
    h_real_i = h_real_i[:run_samples]; h_imag_i = h_imag_i[:run_samples]
    use_real_fhe = bool(cfg['fhe'].get('enable_real_fhe', True)) and not skip_fhe and has_concrete_fhe()
    timings: dict[str, Any] = {'mode': 'real_fhe' if use_real_fhe else 'integer_simulation', 'run_samples': int(run_samples)}
    w_real_list, w_imag_list, per_sample_times = [], [], []
    if use_real_fhe:
        circuit, compile_info = compile_mrt_circuit(h_real_i.shape[1], int(q_meta['qmin']), int(q_meta['qmax']), int(cfg['fhe'].get('inputset_size', 50)), int(cfg['project']['seed']))
        timings.update(compile_info)
        for i in range(run_samples):
            wr, wi, t = run_mrt_circuit_sample(circuit, h_real_i[i], h_imag_i[i])
            w_real_list.append(wr); w_imag_list.append(wi); per_sample_times.append(t['encrypt_run_decrypt_sec'])
    else:
        timings['compile_time_sec'] = 0.0; timings['note'] = 'Real Concrete FHE skipped or unavailable; integer simulation used.'
        for i in range(run_samples):
            wr, wi = run_integer_simulation(h_real_i[i], h_imag_i[i])
            w_real_list.append(wr); w_imag_list.append(wi); per_sample_times.append(0.0)
    w_real_i = np.asarray(w_real_list, dtype=np.int64); w_imag_i = np.asarray(w_imag_list, dtype=np.int64)
    w_real = decode_symmetric(w_real_i, float(q_meta['scale'])); w_imag = decode_symmetric(w_imag_i, float(q_meta['scale']))
    timings['mean_latency_sec_per_sample'] = float(np.mean(per_sample_times)) if per_sample_times else 0.0
    timings['total_latency_sec'] = float(np.sum(per_sample_times)) if per_sample_times else 0.0
    save_npz(results_dir / 'fhe_outputs.npz', w_real=w_real, w_imag=w_imag, w_real_int=w_real_i, w_imag_int=w_imag_i)
    save_json(results_dir / 'timings.json', timings)
    return timings

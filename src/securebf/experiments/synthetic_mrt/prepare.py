from __future__ import annotations
from pathlib import Path
from typing import Any
import numpy as np
from securebf.channels.synthetic import generate_rayleigh_channels
from securebf.core.io import ensure_dir, save_json, save_numpy
from securebf.quantization.calibration import calibrate_symmetric_scale
from securebf.quantization.encoding import encode_symmetric, decode_symmetric
from securebf.quantization.validation import count_overflow_before_clip, quantization_error_report


def run_prepare(cfg: dict[str, Any]) -> dict[str, Any]:
    seed = int(cfg['project']['seed'])
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'
    ensure_dir(data_dir)
    h_real, h_imag = generate_rayleigh_channels(int(cfg['system']['dataset_size']), int(cfg['system']['n_antennas']), seed, bool(cfg['channel'].get('normalize_per_sample', True)))
    h_all = np.concatenate([h_real.ravel(), h_imag.ravel()])
    q_meta = calibrate_symmetric_scale(h_all, int(cfg['quantization']['bit_width']), float(cfg['quantization'].get('percentile', 100.0)))
    h_real_i = encode_symmetric(h_real, q_meta['scale'], q_meta['bit_width'])
    h_imag_i = encode_symmetric(h_imag, q_meta['scale'], q_meta['bit_width'])
    metadata = {
        'experiment': 'synthetic_mrt', 'seed': seed, 'shape': list(h_real.shape), 'quantization': q_meta,
        'overflow_count_real': count_overflow_before_clip(h_real, q_meta['scale'], q_meta['bit_width']),
        'overflow_count_imag': count_overflow_before_clip(h_imag, q_meta['scale'], q_meta['bit_width']),
        'quantization_real': quantization_error_report(h_real, decode_symmetric(h_real_i, q_meta['scale'])),
        'quantization_imag': quantization_error_report(h_imag, decode_symmetric(h_imag_i, q_meta['scale'])),
    }
    save_numpy(data_dir / 'H_real.npy', h_real); save_numpy(data_dir / 'H_imag.npy', h_imag)
    save_numpy(data_dir / 'H_real_int.npy', h_real_i); save_numpy(data_dir / 'H_imag_int.npy', h_imag_i)
    save_json(data_dir / 'metadata.json', metadata)
    return metadata

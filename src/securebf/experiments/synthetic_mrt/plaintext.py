from __future__ import annotations
from pathlib import Path
from typing import Any
from securebf.core.io import ensure_dir, load_numpy, save_npz
from securebf.wireless.mrt import mrt_weights


def run_plaintext(cfg: dict[str, Any]) -> dict[str, Any]:
    data_dir = Path(cfg['project']['data_dir']) / cfg['paths']['data_subdir'] / 'processed'
    results_dir = Path(cfg['project']['results_dir']) / cfg['paths']['results_subdir']
    ensure_dir(results_dir)
    h_real = load_numpy(data_dir / 'H_real.npy'); h_imag = load_numpy(data_dir / 'H_imag.npy')
    w_real, w_imag = mrt_weights(h_real, h_imag)
    save_npz(results_dir / 'plaintext_outputs.npz', w_real=w_real, w_imag=w_imag)
    return {'n_samples': int(h_real.shape[0]), 'n_antennas': int(h_real.shape[1]), 'status': 'ok'}

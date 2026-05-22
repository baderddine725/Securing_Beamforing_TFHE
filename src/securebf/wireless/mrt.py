from __future__ import annotations
import numpy as np


def mrt_weights(h_real: np.ndarray, h_imag: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if h_real.shape != h_imag.shape:
        raise ValueError(f'Shape mismatch: {h_real.shape} vs {h_imag.shape}')
    return h_real.copy(), -h_imag.copy()

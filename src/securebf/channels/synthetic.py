from __future__ import annotations
import numpy as np


def generate_rayleigh_channels(n_samples: int, n_antennas: int, seed: int | None = None, normalize_per_sample: bool = True) -> tuple[np.ndarray, np.ndarray]:
    if n_samples <= 0 or n_antennas <= 0:
        raise ValueError('n_samples and n_antennas must be positive')
    rng = np.random.default_rng(seed)
    h_real = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samples, n_antennas))
    h_imag = rng.normal(0.0, 1.0 / np.sqrt(2.0), size=(n_samples, n_antennas))
    if normalize_per_sample:
        power = np.sqrt(np.mean(h_real**2 + h_imag**2, axis=1, keepdims=True))
        h_real = h_real / np.maximum(power, 1e-12)
        h_imag = h_imag / np.maximum(power, 1e-12)
    return h_real.astype(np.float64), h_imag.astype(np.float64)

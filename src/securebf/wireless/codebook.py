from __future__ import annotations
import numpy as np


def dft_codebook(n_antennas: int, n_beams: int) -> np.ndarray:
    if n_antennas <= 0 or n_beams <= 0:
        raise ValueError('n_antennas and n_beams must be positive')
    antenna_idx = np.arange(n_antennas)
    spatial_grid = np.linspace(-1.0, 1.0, n_beams, endpoint=False)
    beams = [np.exp(1j * np.pi * antenna_idx * u) / np.sqrt(n_antennas) for u in spatial_grid]
    return np.asarray(beams, dtype=np.complex128)

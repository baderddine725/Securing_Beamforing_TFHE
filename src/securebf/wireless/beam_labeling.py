from __future__ import annotations
import numpy as np


def beam_gains(h: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    if h.ndim != 2 or codebook.ndim != 2:
        raise ValueError('h and codebook must be 2D arrays')
    if h.shape[1] != codebook.shape[1]:
        raise ValueError(f'Antenna mismatch: H has {h.shape[1]}, codebook has {codebook.shape[1]}')
    response = h @ np.conjugate(codebook).T
    return np.abs(response) ** 2


def best_beam_labels(h: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    return np.argmax(beam_gains(h, codebook), axis=1).astype(np.int64)

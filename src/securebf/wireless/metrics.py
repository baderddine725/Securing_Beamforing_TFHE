from __future__ import annotations
import numpy as np
from securebf.wireless.beam_labeling import beam_gains


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def complex_from_parts(real: np.ndarray, imag: np.ndarray) -> np.ndarray:
    return real.astype(np.float64) + 1j * imag.astype(np.float64)


def mrt_beamforming_gain(h_real: np.ndarray, h_imag: np.ndarray, w_real: np.ndarray, w_imag: np.ndarray) -> np.ndarray:
    h = complex_from_parts(h_real, h_imag)
    w = complex_from_parts(w_real, w_imag)
    return np.abs(np.sum(h * w, axis=1)) ** 2


def spectral_efficiency_from_gain(gain: np.ndarray, snr_db: float) -> np.ndarray:
    snr_linear = 10.0 ** (snr_db / 10.0)
    return np.log2(1.0 + snr_linear * gain)


def spectral_efficiency_for_labels(h: np.ndarray, codebook: np.ndarray, labels: np.ndarray, snr_db: float) -> np.ndarray:
    gains = beam_gains(h, codebook)
    selected = gains[np.arange(labels.shape[0]), labels.astype(int)]
    return spectral_efficiency_from_gain(selected, snr_db)


def top_k_accuracy_from_scores(scores: np.ndarray, y_true: np.ndarray, k: int = 3) -> float:
    k = min(k, scores.shape[1])
    topk = np.argpartition(scores, -k, axis=1)[:, -k:]
    return float(np.mean([y_true[i] in topk[i] for i in range(len(y_true))]))

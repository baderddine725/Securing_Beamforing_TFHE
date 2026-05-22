from __future__ import annotations
import numpy as np


def signed_integer_range(bit_width: int) -> tuple[int, int]:
    if bit_width < 2:
        raise ValueError('Signed quantization requires bit_width >= 2')
    return -(2 ** (bit_width - 1)) + 1, (2 ** (bit_width - 1)) - 1


def encode_symmetric(x: np.ndarray, scale: float, bit_width: int) -> np.ndarray:
    if scale <= 0:
        raise ValueError('scale must be positive')
    qmin, qmax = signed_integer_range(bit_width)
    x_q = np.rint(x.astype(np.float64) * scale)
    x_q = np.clip(x_q, qmin, qmax)
    return x_q.astype(np.int64)


def decode_symmetric(x_int: np.ndarray, scale: float) -> np.ndarray:
    if scale <= 0:
        raise ValueError('scale must be positive')
    return x_int.astype(np.float64) / scale

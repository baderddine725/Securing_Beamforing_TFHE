from __future__ import annotations
import numpy as np
from securebf.quantization.encoding import signed_integer_range


def count_overflow_before_clip(x: np.ndarray, scale: float, bit_width: int) -> int:
    qmin, qmax = signed_integer_range(bit_width)
    raw = np.rint(x.astype(np.float64) * scale)
    return int(np.sum((raw < qmin) | (raw > qmax)))


def quantization_error_report(x: np.ndarray, x_decoded: np.ndarray) -> dict[str, float]:
    err = x.astype(np.float64) - x_decoded.astype(np.float64)
    return {
        'quantization_mse': float(np.mean(err ** 2)),
        'max_abs_error': float(np.max(np.abs(err))) if err.size else 0.0,
        'relative_error': float(np.mean(np.abs(err)) / (float(np.mean(np.abs(x))) + 1e-12)),
    }


def validate_integer_range(x_int: np.ndarray, bit_width: int) -> bool:
    qmin, qmax = signed_integer_range(bit_width)
    return bool(np.all((x_int >= qmin) & (x_int <= qmax)))

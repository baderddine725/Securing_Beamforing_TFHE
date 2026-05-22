from __future__ import annotations
import numpy as np
from securebf.quantization.encoding import signed_integer_range


def calibrate_symmetric_scale(x: np.ndarray, bit_width: int, percentile: float = 100.0, eps: float = 1e-12) -> dict[str, float | int]:
    qmin, qmax = signed_integer_range(bit_width)
    abs_values = np.abs(x.astype(np.float64).ravel())
    if abs_values.size == 0:
        raise ValueError('Cannot calibrate quantization on empty array')
    max_abs = max(float(np.percentile(abs_values, percentile)), eps)
    scale = float(qmax / max_abs)
    return {'bit_width': int(bit_width), 'qmin': int(qmin), 'qmax': int(qmax), 'max_abs': float(max_abs), 'percentile': float(percentile), 'scale': scale}

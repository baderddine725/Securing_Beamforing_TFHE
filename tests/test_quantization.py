import numpy as np
from securebf.quantization.calibration import calibrate_symmetric_scale
from securebf.quantization.encoding import encode_symmetric, decode_symmetric
from securebf.quantization.validation import validate_integer_range


def test_quantization_roundtrip():
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
    meta = calibrate_symmetric_scale(x, bit_width=8)
    xi = encode_symmetric(x, meta['scale'], 8); xd = decode_symmetric(xi, meta['scale'])
    assert validate_integer_range(xi, 8)
    assert np.mean((x - xd) ** 2) < 1e-4

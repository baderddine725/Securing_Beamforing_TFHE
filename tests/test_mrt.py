import numpy as np
from securebf.wireless.mrt import mrt_weights

def test_mrt_conjugation():
    hr = np.array([[1, 2, 3]]); hi = np.array([[4, -5, 6]])
    wr, wi = mrt_weights(hr, hi)
    assert np.array_equal(wr, hr)
    assert np.array_equal(wi, -hi)

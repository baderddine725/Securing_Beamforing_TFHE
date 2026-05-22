import numpy as np
from securebf.wireless.codebook import dft_codebook
from securebf.wireless.beam_labeling import best_beam_labels

def test_codebook_shape_and_labels():
    cb = dft_codebook(4, 8)
    assert cb.shape == (8, 4)
    assert np.allclose(np.linalg.norm(cb, axis=1), 1.0)
    h = np.ones((3, 4), dtype=np.complex128)
    y = best_beam_labels(h, cb)
    assert y.shape == (3,)
    assert np.all((y >= 0) & (y < 8))

"""Verify the inlined D3Q19 and D3Q7 MRT reference matrices in _collision.py.

History: this file used to call ``_verify_m19_matrices`` / ``_verify_m7_matrices``,
which were removed from ``_collision.py`` during dead-code cleanup — the calls
were left behind and the tests broke (AttributeError). Following the 2D
precedent (tests/flow/test_mrt_inlined_matrices.py, removed in 7036f41), the
verification is re-implemented here directly against the embedded reference
data, which also keeps it out of the module import path:

* D3Q19 — both M and invM are hand-coded tables, so ``M @ invM = I`` is a
  genuine cross-check of the pair.
* D3Q7  — invM7 is derived via np.linalg.inv at import; the test re-derives
  it and compares, guarding against accidental edits of either array.
"""

import numpy as np

from LBM.LBM3D import _collision as collision


def test_mrt_D3Q19_matrix_identity():
    """Hand-coded M19 @ invM19 = I to machine precision."""
    m19 = np.asarray(collision._REF_M19_DATA, dtype=np.float64)
    invm19 = np.asarray(collision._REF_invM19_DATA, dtype=np.float64)
    assert m19.shape == (19, 19)
    assert invm19.shape == (19, 19)
    np.testing.assert_allclose(m19 @ invm19, np.eye(19), atol=1e-12)
    np.testing.assert_allclose(invm19 @ m19, np.eye(19), atol=1e-12)


def test_mrt_D3Q7_matrix_identity():
    """D3Q7 reference pair is square, non-singular, and mutually inverse."""
    m7 = np.asarray(collision._REF_M7_DATA, dtype=np.float64)
    invm7 = np.asarray(collision._REF_invM7_DATA, dtype=np.float64)
    assert m7.shape == (7, 7)
    assert invm7.shape == (7, 7)
    np.testing.assert_allclose(m7 @ invm7, np.eye(7), atol=1e-10)
    # stored inverse matches a fresh derivation (guards manual edits)
    np.testing.assert_allclose(invm7, np.linalg.inv(m7), atol=1e-10)

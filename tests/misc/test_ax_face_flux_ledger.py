"""Zero-JIT gate for `ax688_pyro_long_canary.py::face_flux_lu`.

The ring-weighted column flux is what decides the open question in
`` section 14.3: whether
the source-demand projection OVERRIDES the BC-prescribed inlet flux (it holds `phi = 0` on the
faces whose velocity is prescribed, i.e. it is allowed to add normal velocity there) or simply
exports gas the way the case always did.  The armed leg loses 27.9 % of its N2 against a
baseline's 20.1 % at the same index, and only this column says which of those is a flux the
boundary actually delivered.

So the ruler gets its own contract, including the failure mode this repository has paid for
twice already (report section 8): numpy broadcasting happily pairs `(nr, nz)` with `(nr,)`
and returns a confident wrong answer, or raises deep inside the loop instead of at the gate.
My first version of `face_flux_lu` did exactly that -- `(r[:, None] * rho * v[:, j, 1])`.

Lane: default, pure numpy, no solver, no Taichi.
"""
import importlib.util as _ilu
import pathlib as _pl

import numpy as np
import pytest

_SRC = _pl.Path(__file__).resolve().parents[2] / "scripts/experiments/ax688_pyro_long_canary.py"


def _load():
    spec = _ilu.spec_from_file_location("ax688_pyro_long_canary", _SRC)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Field:
    """The part of a Taichi field a host read needs."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float32)

    def to_numpy(self):
        return self.a


class _Stub:
    """ax convention: i = radial row (nr), j = axial column (nz), v has a 3-slot tail."""

    def __init__(self, nr=5, nz=7, u_z=0.02, rho=1.0):
        i = np.arange(nr)
        self.r_field = _Field(i + 0.5)
        self.dx = 1.0
        self.rho = _Field(np.full((nr, nz), rho, dtype=np.float32))
        v = np.zeros((nr, nz, 3), dtype=np.float32)
        v[:, :, 1] = u_z
        self.v = _Field(v)


def test_the_column_flux_is_the_ring_weighted_sum():
    m = _load()
    s = _Stub()
    got = m.face_flux_lu(s, 3)
    want = float(np.sum((np.arange(5) + 0.5) * 1.0 * 0.02))
    assert got == pytest.approx(want, rel=1e-6), (got, want)
    # the field is uniform in j, so EVERY interior column must read the same number -- this is
    # the identity the AGENTS flux-caliber note calls the ring integral, and it is what makes
    # `Q_out/Q_in` meaningful rather than a compare of two different books.
    assert all(m.face_flux_lu(s, j) == pytest.approx(want, rel=1e-6) for j in (1, 3, 6))


def test_the_dx_factor_is_applied():
    """`r_field` carries metres, so a flux in lattice units divides by dx.  Forgetting it is
    the same 1/dx family that made the ax face-radius bug 2000x at DX=5e-4."""
    m = _load()
    s = _Stub()
    a = m.face_flux_lu(s, 3)
    s.dx = 2.0
    b = m.face_flux_lu(s, 3)
    assert a == pytest.approx(2.0 * b, rel=1e-6), (a, b)


def test_a_transposed_velocity_raises_instead_of_broadcasting():
    m = _load()
    s = _Stub()
    s.v = _Field(np.zeros((7, 5, 3), dtype=np.float32))
    with pytest.raises(AssertionError):
        m.face_flux_lu(s, 3)


def test_the_gate_reads_the_instrument_it_guards():
    """AGENTS: a gate that green-lights because it read nothing is the expensive kind."""
    assert _SRC.exists(), _SRC
    src = _SRC.read_text(encoding="utf-8")
    assert "def face_flux_lu" in src, "the helper is gone -- this module guards a deleted ruler"
    assert "v.shape == rho.shape + (3,)" in src, (
        "the shape assert disappeared, so a mis-sliced field would broadcast again")

"""Zero-JIT gate for `scripts/experiments/ax_expansion_drive_census.py`.

The census is the instrument that REFUTED a diagnosis written in
`` section 12: the
Darcy-capacity throttle changed `u_max` on the expansion arm by 1.4e-5 relative, because the
fastest cells sit in carrier gas that carries no Darcy resistance at all.  A refutation that
lives only in prose is the same failure this repository keeps paying for -- the reading needs
a ruler that can be re-run and that has been shown to bite.

Lane: default, pure numpy, no solver, no Taichi import.
"""
import importlib.util as _ilu
import pathlib as _pl

import numpy as np
import pytest

_SRC = _pl.Path(__file__).resolve().parents[2] / "scripts/experiments/ax_expansion_drive_census.py"


def _load():
    spec = _ilu.spec_from_file_location("ax_expansion_drive_census", _SRC)
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_npz(tmp_path, coef_darcy, solid, v):
    p = _pl.Path(tmp_path) / "ck.npz"
    np.savez(p, coefDarcy=coef_darcy, solid=solid, v=v)
    return p


class TestCensusCounts:
    def test_drag_fraction_and_capacity_are_read_from_the_fields(self, tmp_path):
        m = _load()
        # 10x10 so the "20 fastest cells" set is a strict subset of the grid: with a 4x5
        # fixture every cell is in the top 20, and the assertion on the fast cells would then
        # be a statement about the porous slab as well -- my first version read that as a
        # broken instrument when it was a too-small fixture.
        nr, nz = 10, 10
        cd = np.zeros((nr, nz))
        cd[:3, :] = 1.0e4                 # a porous slab on the first three rows
        so = np.zeros((nr, nz))
        so[:3, :] = 0.6
        v = np.zeros((nr, nz, 3))
        v[3:, :] = (0.2, 0.0, 0.0)        # the fast region is free gas, OUTSIDE the slab
        r = m.census(_write_npz(tmp_path, cd, so, v), nu_lu=0.075)
        assert r["drag_cells"] == 3 * nz, r
        assert abs(r["drag_fraction"] - 3.0 / 10.0) < 1e-12
        assert r["umax_coef_darcy"] == 0.0
        assert r["umax_capacity"] == 1.0
        assert r["top20_capacities"] == [1.0], r["top20_capacities"]
        assert r["cells_capacity_below_99"] == 3 * nz, r

    def test_capacity_bites_inside_the_slab(self, tmp_path):
        """The counterpart leg: move the fastest cell INTO the drag region and the census must
        report a capacity below 1 there.  Without this pair the previous leg could be read as
        'capacity is always 1', which is a property of the fixture rather than of the leg."""
        m = _load()
        nr, nz = 4, 5
        cd = np.zeros((nr, nz))
        cd[:2, :] = 1.0e4
        so = np.zeros((nr, nz))
        so[:2, :] = 0.6
        v = np.zeros((nr, nz, 3))
        v[1, 2, 0] = 0.2
        r = m.census(_write_npz(tmp_path, cd, so, v), nu_lu=0.075)
        assert r["umax_capacity"] < 0.01, r["umax_capacity"]
        # beta = eps * nu * coefDarcy = 0.4 * 0.075 * 1e4 = 300 -> 1/(1+150)
        assert abs(r["umax_capacity"] - 1.0 / 151.0) < 1e-9, r["umax_capacity"]

    def test_missing_nu_lu_does_not_fake_a_capacity(self):
        """`beta` needs the lattice viscosity.  Without it the instrument must report
        undecidable (NaN) rather than a plausible number -- a default here would let a later
        reader quote a capacity that was never computed."""
        m = _load()
        import tempfile
        nr, nz = 3, 3
        cd = np.full((nr, nz), 5.0e3)
        with tempfile.TemporaryDirectory() as t:
            r = m.census(_write_npz(t, cd, np.zeros((nr, nz)), np.zeros((nr, nz, 3))),
                         nu_lu=None)
        assert np.isnan(r["umax_capacity"])
        assert r["cells_capacity_below_99"] == -1

    def test_a_checkpoint_without_the_fields_is_named_not_silently_zeroed(self, tmp_path):
        m = _load()
        p = _pl.Path(tmp_path) / "bare.npz"
        np.savez(p, rho=np.ones((2, 2)))
        with pytest.raises(SystemExit):
            m.census(p, nu_lu=0.05)

    def test_the_instrument_is_in_version_control(self):
        """AGENTS: judgement probes must not live in `_tmp/`, which is gitignored and
        evaporates.  The census refuted a published diagnosis, so its loss would silently
        restore the wrong one."""
        assert _SRC.exists(), _SRC

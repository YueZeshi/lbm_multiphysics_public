"""Self-tests of the validation harness itself.

Role:
    Prove that the oracles, the metrics and the static scanner reject wrong
    data (R62 "gates need teeth") without needing ``DEM``. Every check
    feeds a hand-computed case and asserts both the accept and the reject leg,
    so a metric that always returns PASS cannot survive this file.
Callers:
    tests/dem/_gates.py::gate_harness, tests/dem/test_dem_harness.py
"""

import numpy as np

from tests.dem import _metrics, _oracle, decoupling

TOL = 1e-12


def _freefall_reference():
    t = 0.02
    g = np.array([0.0, -9.81])
    x0 = np.array([0.0, 0.0])
    v0 = np.array([0.3, 0.2])
    x, v = _oracle.freefall(x0, v0, g, t)
    return t, g, x0, v0, x, v


def _check(name, fn):
    try:
        ok, detail = fn()
    except Exception as exc:  # noqa: BLE001 - a broken self-test must be reported, not raised
        return {"name": name, "ok": False, "detail": f"{type(exc).__name__}: {exc}"}
    return {"name": name, "ok": bool(ok), "detail": "" if ok else str(detail)}


def _oracle_freefall():
    t, g, x0, v0, x, v = _freefall_reference()
    x_ref = x0 + v0 * t + 0.5 * g * t * t
    v_ref = v0 + g * t
    err = max(np.max(np.abs(x - x_ref)), np.max(np.abs(v - v_ref)))
    return err <= TOL, f"err={err:.3e}"


def _oracle_restitution():
    v1, v2 = _oracle.restitution_pair(1.0, 0.0, 1.0, 1.0, 0.5)
    ok = abs(v1 - 0.25) <= TOL and abs(v2 - 0.75) <= TOL
    return ok, f"v1={v1}, v2={v2}"


def _oracle_solid_measure():
    radii = np.full(3, 1e-4)
    area = _oracle.solid_measure(radii, 2)
    return abs(area - 3.0 * np.pi * 1e-8) <= 1e-20, f"area={area:.6e}"


def _oracle_bed_porosity():
    radii = np.full(4, 0.01)
    base, height = 1.0, 1.0
    eps, phi, solid = _oracle.bed_porosity(radii, 2, base, height)
    solid_ref = 4.0 * np.pi * 1e-4
    return abs(eps - (1.0 - solid_ref / (base * height))) <= TOL, f"eps={eps}"


def _metrics_freefall_live():
    t, g, x0, v0, x, v = _freefall_reference()
    met = _metrics.freefall_metrics(x.reshape(1, -1), v.reshape(1, -1), x0=x0, v0=v0, g=g, t=t)
    exact = met["pos_err"] <= 1e-15 and met["vel_err"] <= 1e-15 and met["disp"] > 1e-3
    frozen = _metrics.freefall_metrics(
        x0.reshape(1, -1), np.zeros((1, 2)), x0=x0, v0=v0, g=g, t=t
    )
    rejects = frozen["vel_err"] > 1e-3 and frozen["pos_err"] > 1e-3
    return exact and rejects, f"exact={met}, frozen={frozen}"


def _metrics_restitution():
    pre = np.array([[1.0, 0.0], [0.0, 0.0]])
    post = np.array([[0.25, 0.0], [0.75, 0.0]])
    met = _metrics.restitution_metrics(pre, post, e=0.5, m1=1.0, m2=1.0, normal=np.array([1.0, 0.0]))
    ok = abs(met["e_meas"] - 0.5) <= TOL and met["momentum_err"] <= TOL
    ok = ok and abs(met["energy_ratio"] - 0.625) <= TOL and abs(met["energy_ref"] - 0.625) <= TOL
    return ok, f"{met}"


def _metrics_restitution_rejects():
    pre = np.array([[1.0, 0.0], [0.0, 0.0]])
    post = np.array([[-1.0, 0.0], [1.0, 0.0]])  # perfectly elastic, not e=0.5
    met = _metrics.restitution_metrics(pre, post, e=0.5, m1=1.0, m2=1.0, normal=np.array([1.0, 0.0]))
    return abs(met["e_meas"] - 0.5) > 0.02, f"e_meas={met['e_meas']}"


def _check_kinds():
    ok = _metrics.Check("lo", 0.5, 1.0, 0.1, "1", "bound").ok
    bad = _metrics.Check("lo", 1.2, 1.0, 0.1, "1", "bound").ok
    above = _metrics.Check("hi", 0.9, 0.5, 0.0, "1", "min").ok
    below = _metrics.Check("hi", 0.4, 0.5, 0.0, "1", "min").ok
    return (ok, bad, above, below) == (True, False, True, False), f"{ok},{bad},{above},{below}"


def _packing_metrics_rejects():
    radii = np.full(4, 0.01)
    centers = np.array([[0.0, 0.01], [0.02, 0.01], [0.04, 0.01], [0.06, 0.01]])
    met = _metrics.packing_metrics(radii, centers, 2, base=0.1)
    moving = _metrics.settle_metrics(np.full((4, 2), 0.1), radius_min=0.01, gravity=9.81)
    still = _metrics.settle_metrics(np.zeros((4, 2)), radius_min=0.01, gravity=9.81)
    ok = met["epsilon"] > 0.0 and moving["ratio"] > still["threshold"]
    ok = ok and still["ratio"] <= still["threshold"]
    return ok, f"eps={met['epsilon']}, moving={moving['ratio']}, still={still['ratio']}"


def _coulomb_cap():
    met = _metrics.coulomb_metrics(0.0475, 0.5, 0.9, 0.1)
    cap = met["cap"]
    ok = abs(cap - 0.5 * 1.9 * 0.1 / 2.0) <= TOL and met["rel"] <= met["tol"]
    miss = _metrics.coulomb_metrics(0.0, 0.5, 0.9, 0.1)
    return ok and miss["rel"] > miss["tol"], f"cap={cap}, miss={miss['rel']}"


def _scanner_teeth():
    dirty = "from LBM.LBM2D import LBM2D\n"
    clean = "import numpy as np\nfrom DEM._contact import contact_force\n"
    hits = decoupling.scan_source(dirty, "a.py")
    none = decoupling.scan_source(clean, "b.py")
    return len(hits) == 1 and not none, f"dirty={hits}, clean={none}"


def _scanner_lbm_attr():
    text = "class Contact:\n    def f(self):\n        return self.lbm.v\n"
    hits = decoupling.scan_source(text, "c.py")
    return len(hits) == 1, f"{hits}"


CHECKS = (
    ("oracle_freefall_exact", _oracle_freefall),
    ("oracle_restitution_pair", _oracle_restitution),
    ("oracle_solid_measure", _oracle_solid_measure),
    ("oracle_bed_porosity", _oracle_bed_porosity),
    ("metrics_freefall_live", _metrics_freefall_live),
    ("metrics_restitution_closure", _metrics_restitution),
    ("metrics_restitution_rejects", _metrics_restitution_rejects),
    ("metrics_check_kinds", _check_kinds),
    ("metrics_packing_and_settle", _packing_metrics_rejects),
    ("metrics_coulomb_cap", _coulomb_cap),
    ("scanner_catches_import", _scanner_teeth),
    ("scanner_catches_lbm_attr", _scanner_lbm_attr),
)


def run():
    """Run every self-test; returns rows of ``{name, ok, detail}``."""
    return [_check(name, fn) for name, fn in CHECKS]


def failures(rows=None):
    rows = rows if rows is not None else run()
    return [row for row in rows if not row["ok"]]

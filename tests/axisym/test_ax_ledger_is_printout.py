"""The pressureEvolution ledger is an EXPOSURE, not a dynamics consumer (ax AB BGK).

Scope: axisymmetric + AB streaming + BGK only.

What this gate pins down (each item was an audit claim; a claim without a gate is
a comment):

1. ``_p_abs`` / ``_p_rho_g`` / ``_p_div`` are written by the publish kernels in
   ``_pressure.py`` and read by nobody in the dynamics path.  If that ever
   changes, the "the ledger is a printout" conclusion is dead and the whole
   pressure/density-decoupling argument has to be redone -- so this test must
   fail loudly at that moment.
2. The ONLY momentum-bearing part of the ledger is ``ledger_source_weight``: an
   injected population must carry the local momentum (``sum_q w_q e_q = u``)
   while adding no mass (``sum_q w_q = 1``).  Both identities are checked against
   the armed ``@ti.func``, not against a copy of the formula.
3. The pressure map is AFFINE in the lattice density, and its slope over the
   local reference density is exactly ``c_s^2 = u_ref^2/3`` -- i.e. one unit of
   injected real density raises ``p_abs`` by exactly ``c_s^2``.  A map that
   drifted back to ``p = P0 * rho`` would break identity 3 (and with it the
   claim that the injected-mass pressure response is ``c_s^2 drho_real``).

Audit:  (B4).
"""
import re
from pathlib import Path

import pytest
import taichi as ti

from LBM.common._pressure_ledger import (
    ledger_p_abs,
    ledger_pressure_scale,
    ledger_rho_g,
    ledger_source_weight,
)
from LBM.LBM_ax._core import E9, W9

SRC = Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM_ax"

# Modules that make up the AB+BGK dynamics path.  None of them may touch the
# published ledger fields.
DYNAMICS_MODULES = (
    "_flow.py",
    "_collision.py",
    "_evolution.py",
    "_chemical.py",
    "_step_sources.py",
)

LEDGER_FIELDS = ("_p_abs", "_p_rho_g", "_p_div")


def _ensure_runtime():
    """Reuse the session's Taichi runtime instead of resetting it."""
    try:
        ti.lang.impl.get_runtime()
    except Exception:
        ti.init(arch=ti.cpu)


def _files_mentioning(field):
    """Files that use ``field`` as a whole identifier.

    ``_p_rho_g_ref`` (the Plan-D source book) must NOT count as a reader of the
    published ``_p_rho_g`` ledger field -- a substring scan reports a false
    positive there, and that false positive is exactly the kind of "the ledger is
    consumed" claim this gate exists to prevent.
    """
    pattern = re.compile(rf"{re.escape(field)}(?![_A-Za-z0-9])")
    hits = []
    for path in sorted(SRC.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if pattern.search(text):
            hits.append(path.name)
    return hits


@pytest.mark.parametrize("field", LEDGER_FIELDS)
def test_the_published_ledger_fields_have_no_dynamics_consumer(field):
    holders = _files_mentioning(field)
    assert holders, f"{field} vanished from src/LBM/LBM_ax -- the ledger moved, retarget this gate"
    for name in DYNAMICS_MODULES:
        assert name not in holders, (
            f"{field} is now read/declared in {name}: the ledger stopped being a "
            "printout.  Re-derive the pressure-density argument in "
            "docs/audit/ax_reaudit_2026-10-23/README.md B4 before relaxing this."
        )
    # The only legitimate holders: the field declaration (``_core.py``) and the
    # publish/summary kernels (``_pressure.py``).
    assert set(holders) <= {"_core.py", "_pressure.py"}, (
        f"unexpected ledger holders {holders}"
    )


@ti.kernel
def _probe_source_weight(rho: ti.f64, ux: ti.f64, uy: ti.f64,
                         out: ti.template()):
    """Sum the source weights over the D2Q9 set for one velocity."""
    for _ in range(1):
        m0 = 0.0
        m1 = ti.Vector([0.0, 0.0])
        for k in ti.static(range(9)):
            eu = E9[k][0] * ux + E9[k][1] * uy
            w = ledger_source_weight(W9[k], eu, 1.0)
            m0 += w
            m1 += w * ti.Vector([float(E9[k][0]), float(E9[k][1])])
        out[0] = m0
        out[1] = m1[0]
        out[2] = m1[1]


def test_the_source_weight_carries_momentum_and_adds_no_mass():
    """``sum_q w_q = 1`` and ``sum_q w_q e_q = u`` (to the kernel's f32 book).

    The armed ``@ti.func`` is evaluated inside a kernel whose default float book
    is f32 (production runs f32 too), so the identities hold to ~f32 epsilon, not
    to 1e-12.  That is the honest tolerance: the claim being tested is that the
    injected population carries the momentum and adds no mass, not that the
    rounding is exact.
    """
    _ensure_runtime()
    out = ti.field(ti.f64, shape=3)

    for ux, uy in ((0.0, 0.0), (0.03, -0.02), (-0.05, 0.01)):
        _probe_source_weight(1.0, ux, uy, out)
        assert out[0] == pytest.approx(1.0, abs=1e-6), (
            "sum_q w_q(1+3 e.u) must stay 1: the source weight adds no mass"
        )
        assert out[1] == pytest.approx(ux, abs=1e-6)
        assert out[2] == pytest.approx(uy, abs=1e-6)


@ti.kernel
def _probe_map(p0: ti.f64, r_mix: ti.f64, T: ti.f64, u_ref: ti.f64,
               rho: ti.f64, out: ti.template()):
    for _ in range(1):
        k = ledger_pressure_scale(p0, r_mix, T, u_ref)
        out[0] = k
        out[1] = ledger_p_abs(p0, rho, k)
        out[2] = ledger_rho_g(ledger_p_abs(p0, rho, k), r_mix, T)


@pytest.mark.parametrize("T", [305.0, 736.0, 879.0])
def test_the_pressure_map_is_affine_with_slope_cs2_over_the_local_reference(T):
    _ensure_runtime()
    p0, r_mix, u_ref, rho_ref_state = 101325.0, 296.9443, 0.2, 1.0
    out = ti.field(ti.f64, shape=3)

    _probe_map(p0, r_mix, T, u_ref, rho_ref_state, out)
    k = out[0]
    assert out[1] == pytest.approx(p0, rel=1e-15), (
        "rho_lattice = 1 must map EXACTLY onto the reference pressure"
    )
    rho_ref = p0 / (r_mix * T)
    assert k / rho_ref == pytest.approx(u_ref ** 2 / 3.0, rel=1e-12), (
        "the slope over the local reference density must be c_s^2 = u_ref^2/3; "
        "a 'p = P0 * rho' map would give P0/rho_ref instead"
    )

    # Affine, not proportional: p - P0 = c_s^2 * (rho_real - rho_ref) at T.
    # The difference is formed between two ~1e5 Pa numbers, so its f64 noise is
    # ulp(p0)/increment ~ 3e-7 relative -- compare with rel=1e-6, not 1e-12.
    drho_real = 0.01 * rho_ref
    drho_lat = drho_real / rho_ref
    _probe_map(p0, r_mix, T, u_ref, rho_ref_state + drho_lat, out)
    assert out[1] - p0 == pytest.approx(u_ref ** 2 / 3.0 * drho_real, rel=1e-6), (
        "the injected-mass pressure response must be c_s^2 * drho_real"
    )
    # And the real density is the ideal-gas image of the map's own p_abs, i.e. it
    # follows 1/T separately from the carrier.
    assert out[2] == pytest.approx(out[1] / (r_mix * T), rel=1e-14)

"""LBM.common._pressure_ledger -- the ONE p / rho_g arithmetic of pressureEvolution.

Role:
    ``@ti.func`` bodies publishing the absolute pressure and the REAL gas density from
    the lattice state, plus the momentum book of a mass source, so ``LBM_ax`` and
    ``LBM2D`` run the SAME arithmetic for the same role (R13).

    * ``ledger_p_abs``: affine map ``p_abs = P0 + k_pa*(rho_lattice - 1)`` [Pa], with
      ``k_pa = rho_ref(T) u_ref^2 / 3`` from ``ledger_pressure_scale`` and
      ``rho_ref(T) = P0/(R_mix T)`` at the CELL'S OWN temperature.  The lattice density is
      an affine image of the pressure, not a density: slope = lattice sound speed
      (``c_s = (1/sqrt 3) dx/dt``) times the local reference density; ``c_s`` is frozen
      (``cs^2 = 1/3``) and what follows T is the density scale (the mass-source conversion
      divides by the local ``p/(R T)``).  Do NOT freeze the slope to a declared ``T_ref``:
      map and injector then disagree by ``T/T_ref`` (2.03x on the 620 K leg).
    * ``ledger_rho_g``: ``p_abs/(R_mix T)`` [kg/m3]; ``ledger_source_weight``: ``w_q (1 + 3 e.u/theta)``, ``theta = 1.0``.

Callers:
    ``LBM_ax/_pressure.py``, ``LBM2D/_pressure.py`` (publish + seed kernels); injectors
    in ``LBM_ax/_evolution.py``, ``LBM_ax/_flow.py``, ``LBM2D/_flow.py``.
"""

import taichi as ti

from ..util.constant import EPS, P_ABS_FLOOR

# Physical floor of the absolute pressure [Pa]: ``p_abs`` can only go non-positive
# through a non-physical transient (negative density overshoot), which would poison
# ``rho_g = p/(R T)``; the floor sits far below any declared reference (~1e5 Pa).
# Single-sourced in ``util/constant.py`` (R19) -- do NOT re-inline the literal:
# gate = ``tests/core/test_p_abs_floor_single_source.py``.


@ti.func
def ledger_p_abs(p0, rho, k_pa):
    """Absolute pressure [Pa] from the affine lattice map.

    ``p_abs = P0 + k_pa * (rho_lattice - 1)``, floored at ``P_ABS_FLOOR``; ``P0`` is
    ``flowProperties.gasState.referencePressure`` (where ``rho = 1``) and ``k_pa``
    [Pa per unit lattice density] comes from ``ledger_pressure_scale``.  Formed in f64:
    1e5 Pa in f32 has a 7.8e-3 Pa ulp, larger than a mild source's increment.
    """
    return ti.max(ti.cast(p0, ti.f64)
                  + ti.cast(k_pa, ti.f64) * (ti.cast(rho, ti.f64) - 1.0),
                  P_ABS_FLOOR)


@ti.func
def ledger_pressure_scale(p0, r_mix, T, u_ref):
    """Slope of the lattice-density -> absolute-pressure map [Pa / unit rho].

    ``k = rho_ref u_ref^2 / 3`` with ``rho_ref = P0/(R_mix T)``, ``u_ref = dx/dt``:
    lattice pressure is ``c_s^2 rho`` (``c_s^2 = 1/3``, physical
    ``c_s = (1/sqrt 3) u_ref``), so ``p - P0 = rho_ref c_s^2 (rho - 1)``.  ``T`` [K] is
    the LOCAL cell temperature, NOT a reference: the density unit 1 stands for is the gas
    at ``(P0, T)``, and the conversion divides by that same density.  A frozen ``T_ref``
    would make the two scales disagree by ``T/T_ref`` (2.03x at 620 K, T_ref = 305 K).
    """
    r = ti.max(ti.cast(r_mix, ti.f64), ti.cast(EPS, ti.f64))
    t = ti.max(ti.cast(T, ti.f64), 1.0)
    rho_ref = ti.cast(p0, ti.f64) / (r * t)
    u = ti.cast(u_ref, ti.f64)
    return rho_ref * u * u / 3.0


@ti.func
def ledger_rho_g(p_abs, r_mix, T):
    r = ti.max(ti.cast(r_mix, ti.f64), ti.cast(EPS, ti.f64))
    t = ti.max(ti.cast(T, ti.f64), 1.0)
    return p_abs / (r * t)


@ti.func
def ledger_source_weight(w_q, eu, theta):
    """Weight that makes an injected population carry the local velocity.

    ``eu`` is ``e_q . u`` already projected by the caller; ``theta`` is the sound-speed
    book's temperature ratio, 1.0 in every caller (one fixed ``cs^2 = 1/3`` book).  This
    is the online (first-order) equilibrium term that makes ``sum w e`` equal the
    momentum of the injected mass instead of zero.
    """
    return w_q * (1.0 + 3.0 * eu / theta)

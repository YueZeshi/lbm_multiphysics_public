"""Probe the DEM v1 integrator/contact choices against the frozen V3 criteria.

Role: answer, with numbers, the questions the pre-registered V3 cases depend on:
  (1) is V3.1b's convergence order observable for a constant force with a
      second-order symplectic integrator (velocity Verlet)?
  (2) what energy error does a linear spring-dashpot pair reach at practical
      dt/t_c -- i.e. how many substeps does V3.3's 1e-10 tolerance need?
  (3) does the e -> zeta (Tsuji) calibration reproduce V3.2's [0.49, 0.51] band
      when the wall is a spring-dashpot contact?
  (4) what does an impulse+projection wall give for V3.2/V3.5 (the model this
      design recommends)?

Callers: research instrument only; nothing in src/ imports it.  Run:
  .venv/Scripts/python.exe scripts/experiments/dem_integrator_probe.py

All state is SI (m, s, kg); the integration is the velocity Verlet the
DEMSystem kernel must use:

    v_half = v + 0.5*a(x)*dt
    x      = x + v_half*dt
    v      = v_half + 0.5*a(x)*dt
"""

import math

import numpy as np

T_C = 2.0e-5  # contact duration scale [s] for the pair/wall probes


def zeta_from_e(e: float) -> float:
    """Tsuji damping ratio for a linear spring-dashpot normal contact."""
    if not 0.0 < e <= 1.0:
        raise ValueError("e must be in (0, 1]")
    if e == 1.0:
        return 0.0
    ln_e = math.log(e)
    return -ln_e / math.sqrt(math.pi**2 + ln_e**2)


def richardson_order(errs: list[float]) -> float:
    """Order from three halving-dt legs; NaN when the errors are roundoff."""
    e1, e2, e3 = errs
    if max(e1, e2, e3) < 1.0e-14:
        return float("nan")
    denom = e2 - e3
    if denom <= 0.0:
        return float("nan")
    ratio = (e1 - e2) / denom
    if ratio <= 0.0:
        return float("nan")
    return math.log(ratio) / math.log(2.0)


def verlet_free_fall(dt: float, t_end: float, g: float = 9.81) -> float:
    """Absolute error of z(t_end) against -0.5*g*t^2 (downward negative)."""
    n = int(round(t_end / dt))
    z, v = 0.0, 0.0
    for _ in range(n):
        v_half = v - 0.5 * g * dt
        z = z + v_half * dt
        v = v_half - 0.5 * g * dt
    return abs(z + 0.5 * g * (n * dt) ** 2)


def verlet_harmonic(dt: float, t_end: float, omega: float = 2.0 * math.pi) -> float:
    """Absolute error of x(t_end) against cos(omega*t); x(0)=1, v(0)=0."""
    n = int(round(t_end / dt))
    x, v = 1.0, 0.0
    for _ in range(n):
        v_half = v - 0.5 * omega**2 * x * dt
        x = x + v_half * dt
        v = v_half - 0.5 * omega**2 * x * dt
    return abs(x - math.cos(omega * (n * dt)))


def pair_head_on(n_dt: int, e: float = 1.0, m: float = 1.0) -> dict:
    """Two equal masses in contact at t=0, closing at +/-1 m/s (radius sum 1)."""
    dt = T_C / n_dt
    zeta = zeta_from_e(e)
    omega_d = math.pi / T_C                     # half period = T_C
    omega_n = omega_d / math.sqrt(1.0 - zeta**2)
    m_eff = 0.5 * m
    k = m_eff * omega_n**2
    c = 2.0 * zeta * m_eff * omega_n

    x1, x2 = -0.5, 0.5
    v1, v2 = 1.0, -1.0
    ke_in = 0.5 * m * (v1 * v1 + v2 * v2)
    t = 0.0
    for _ in range(int(3.0 * T_C / dt)):
        sep = x2 - x1
        f = k * (1.0 - sep) + c * (v1 - v2) if sep < 1.0 else 0.0
        v1h = v1 - 0.5 * (f / m) * dt
        v2h = v2 + 0.5 * (f / m) * dt
        x1 += v1h * dt
        x2 += v2h * dt
        sep = x2 - x1
        f = k * (1.0 - sep) + c * (v1h - v2h) if sep < 1.0 else 0.0
        v1 = v1h - 0.5 * (f / m) * dt
        v2 = v2h + 0.5 * (f / m) * dt
        t += dt
        if t > 0.5 * T_C and sep >= 1.0 and (v2 - v1) > 0.0:
            ke_out = 0.5 * m * (v1 * v1 + v2 * v2)
            return {
                "e_measured": abs((v2 - v1) / 2.0),
                "energy_rel_err": abs(ke_out - ke_in) / ke_in,
                "momentum_rel_err": abs(v1 + v2) / 2.0,  # p_in is exactly zero
            }
    return {"e_measured": float("nan"), "energy_rel_err": float("nan"),
            "momentum_rel_err": float("nan")}


def wall_spring_impact(e: float, n_dt: int, m: float = 1.309e-6,
                       r: float = 5.0e-4, v0: float = -0.5) -> dict:
    """Sphere starting on a spring-dashpot wall, g=0 like V3.2."""
    dt = T_C / n_dt
    zeta = zeta_from_e(e)
    omega_n = (math.pi / T_C) / math.sqrt(1.0 - zeta**2)
    k = m * omega_n**2
    c = 2.0 * zeta * m * omega_n
    z, v = r, v0
    v_in = None
    for _ in range(int(5.0 * T_C / dt)):
        f = k * (r - z) - c * v if z < r else 0.0
        v_half = v + 0.5 * (f / m) * dt
        z += v_half * dt
        f = k * (r - z) - c * v_half if z < r else 0.0
        v = v_half + 0.5 * (f / m) * dt
        if v_in is None and z < r:
            v_in = v
        if v_in is not None and z >= r and v > 0.0:
            return {"converged": True, "e_measured": abs(v / v_in),
                    "energy_ratio": (v / v_in) ** 2}
    return {"converged": False}


def wall_impulse_impact(e: float, dt: float = 1.0e-4, r: float = 5.0e-4,
                        z0: float = 1.5e-3, v0: float = -0.5) -> dict:
    """Projection wall: project to z=r, then v_n' = -e*v_n (exact by design)."""
    z, v = z0, v0
    for _ in range(int(1.0 / dt)):
        z += v * dt
        if z < r:
            z = r
            v_in = v
            v = -e * v
            return {"converged": True, "e_measured": abs(v / v_in),
                    "energy_ratio": (v / v_in) ** 2}
    return {"converged": False}


def rest_impulse(dt: float = 1.0e-4, g: float = 9.81, r: float = 5.0e-4,
                 t_end: float = 2.0) -> dict:
    """Particle resting on a projection wall: penetration and jitter floor."""
    z, v = r + 1.0e-9, 0.0
    tail = []
    n = int(t_end / dt)
    for i in range(n):
        v += -g * dt
        z += v * dt
        if z < r:
            z = r
            v = 0.0
        if i > 0.8 * n:
            tail.append(v)
    return {"penetration_rel": max(0.0, (r - z) / r),
            "v_rms_m_s": float(np.sqrt(np.mean(np.square(tail))))}


def main() -> int:
    print("== V3.1 free fall: velocity Verlet is EXACT for a constant force ==")
    errs = []
    for dt in (1.0e-4, 5.0e-5, 2.5e-5):
        err = verlet_free_fall(dt, 0.5) / 1.22625
        errs.append(err)
        print(f"  dt={dt:.3e}  z_rel_err={err:.3e}")
    print(f"  Richardson p_order_z = {richardson_order(errs):.3f}"
          "  (NaN = roundoff-limited => V3.1b is ill-posed)")

    print("\n== harmonic oscillator (well-posed order leg, candidate V3.6) ==")
    he = []
    for dt in (1.0e-4, 5.0e-5, 2.5e-5):
        e = verlet_harmonic(dt, 0.25)
        he.append(e)
        print(f"  dt={dt:.3e}  |x-x_exact|={e:.3e}")
    print(f"  Richardson p_order = {richardson_order(he):.3f}")

    print(f"\n== V3.3 pair head-on e=1 (soft sphere), T_C={T_C:.1e} s ==")
    for n in (10, 20, 50, 100, 200, 500, 1000, 4000):
        r = pair_head_on(n, 1.0)
        print(f"  dt=T_C/{n:<5d}  e_meas={r['e_measured']:.10f}  "
              f"KE_rel_err={r['energy_rel_err']:.3e}  "
              f"P_rel_err={r['momentum_rel_err']:.3e}")

    print("\n== V3.2 spring-dashpot wall, e=0.5, g=0 ==")
    for n in (10, 20, 50, 100, 200, 500):
        r = wall_spring_impact(0.5, n)
        if not r["converged"]:
            print(f"  dt=T_C/{n:<5d}  no clean bounce")
            continue
        print(f"  dt=T_C/{n:<5d}  e_meas={r['e_measured']:.6f}  "
              f"energy_ratio={r['energy_ratio']:.6f}")

    print("\n== V3.2/V3.5 impulse+projection wall (recommended) ==")
    r = wall_impulse_impact(0.5)
    print(f"  e_meas={r['e_measured']:.12f}  energy_ratio={r['energy_ratio']:.12f}")
    r = rest_impulse()
    print(f"  resting: penetration_rel={r['penetration_rel']:.3e}  "
          f"v_rms={r['v_rms_m_s']:.3e} m/s")

    print("\n== substeps for the packing case (glass r=0.5 mm, dt_frame=1e-4) ==")
    rho, r = 2500.0, 5.0e-4
    m = rho * 4.0 / 3.0 * math.pi * r**3
    for k in (1.0e4, 1.0e5, 1.0e6):
        omega = math.sqrt(k / (0.5 * m))
        n_sub = math.ceil(1.0e-4 * omega / 0.4)
        print(f"  k_n={k:.0e} N/m  m={m:.3e} kg  omega_max={omega:.3e} 1/s  "
              f"n_sub={n_sub}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

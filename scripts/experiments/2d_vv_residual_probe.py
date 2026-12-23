"""Discriminate the two residual code-verification errors in benchmarks/vv2d.

H1 (poiseuille u_max -1.14%): O(Ma^2) compressibility of the benchmark
    setup (u_max = 0.120 LU -> Ma = 0.208 at fx=1e-4).
    Signature: error scales ~ fx^2 (fx/4 -> err/16). If instead the error
    is fx-independent, it is a solver-side nu_eff / effective-width offset.

H2 (diffusion D ratio +5.1%): raw second-moment sigma^2(t) inflation by
    periodic wrap (mass wrapped to the far side counts at distance ~L,
    not its true small distance) once the Gaussian tail reaches the box.
    Signature: the Fourier fundamental-mode decay D (exact on a periodic
    domain for linear diffusion, no wrap contamination) should read ~1.00
    while the moment method inflates with time. If Fourier D is also +5%
    at short times, the scalar solver itself has D_eff != D.

Usage:
    .venv/Scripts/python.exe scripts/experiments/2d_vv_residual_probe.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "benchmarks" / "vv2d"))

import numpy as np  # noqa: E402
import run_vv_suite as vv  # noqa: E402  (reuse the suite's solver construction)


# ── H1: poiseuille fx-scaling ────────────────────────────────────────
def poiseuille_at(fx, steps=10000, nx=40, ny=20, nu=0.0375):
    from LBM.util.flag import BC_FLOW

    s = vv._new_solver(f"probe_poi_{fx:.1e}", nx, ny)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(nu)
    s.ext_f[None] = [fx, 0.0, 0.0]
    s.init_simulation()
    for _ in range(steps):
        s.step()
    ux = s.v.to_numpy()[:, :, 0, 0]
    umax = float(ux.max())
    umax_th = fx * (ny - 1) ** 2 / (8.0 * nu)
    rho = None
    try:
        rho = s.rho.to_numpy()
    except Exception:
        pass
    vv._init_taichi()  # reset taichi so the next solver builds cleanly
    return {
        "fx": fx,
        "umax": umax,
        "umax_th": umax_th,
        "err_pct": (umax - umax_th) / umax_th * 100.0,
        "Ma": umax_th / (1.0 / np.sqrt(3.0)),
        "rho_drop": None if rho is None else float(rho.max() - rho.min()),
    }


# ── H2: diffusion moment vs Fourier-mode ─────────────────────────────
def diffusion_probe(steps=1500, n=48, d_set=0.01, sigma0=3.0, sample=100):
    from LBM.util.flag import BC_FLOW

    s = vv._new_solver("probe_diff", n, n, fp="f32", thermal=True)
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    s.set_fluid_thermal_diff(d_set)
    x = np.arange(n, dtype=np.float64) + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    blob = np.exp(-((X - n / 2) ** 2 + (Y - n / 2) ** 2) / (2 * sigma0**2))
    s.init_field(s.TF.S, blob.astype(np.float32)[..., None])
    s.init_kernel()

    k = 2.0 * np.pi / n
    c = n / 2.0
    ts, sig2, amp = [0], [], []
    f0 = s.TF.S.to_numpy().astype(np.float64)[..., 0]
    m0 = f0.sum()
    sig2.append(float(((f0 * (X - c) ** 2).sum() + (f0 * (Y - c) ** 2).sum()) / m0))
    amp.append(
        np.hypot(abs((f0 * np.exp(1j * k * X)).sum()), abs((f0 * np.exp(1j * k * Y)).sum())) / m0
    )
    for t in range(1, steps + 1):
        s.step()
        if t % sample == 0:
            f = s.TF.S.to_numpy().astype(np.float64)[..., 0]
            m = f.sum()
            sig2.append(float(((f * (X - c) ** 2).sum() + (f * (Y - c) ** 2).sum()) / m))
            amp.append(
                np.hypot(abs((f * np.exp(1j * k * X)).sum()), abs((f * np.exp(1j * k * Y)).sum()))
                / m
            )
            ts.append(t)
    ts_a = np.asarray(ts, dtype=np.float64)
    sig2_a = np.asarray(sig2)
    amp_a = np.asarray(amp)

    # moment-method D over the full window and pre-wrap subwindows
    def moment_d(t_cut):
        m_ = ts_a <= t_cut
        slope = np.polyfit(ts_a[m_], sig2_a[m_], 1)[0]
        return slope / 4.0, m_.sum()

    # Fourier fundamental-mode decay: ln(amplitude) slope = -D k^2
    ln_a = np.log(amp_a)
    slope = np.polyfit(ts_a, ln_a, 1)[0]
    d_fourier = -slope / k**2
    # short-window Fourier fit as well (t <= 600)
    m_ = ts_a <= 600
    d_fourier_short = -np.polyfit(ts_a[m_], ln_a[m_], 1)[0] / k**2

    res = {
        "d_set": d_set,
        "sig2_full": sig2_a.tolist(),
        "moment_D_full": moment_d(steps)[0],
        "moment_D_800": moment_d(800)[0],
        "moment_D_600": moment_d(600)[0],
        "fourier_D_full": float(d_fourier),
        "fourier_D_short": float(d_fourier_short),
        "r2_moment_full": 0.0,
    }
    fit = np.polyfit(ts_a, sig2_a, 1)
    res["r2_moment_full"] = float(
        1 - np.sum((sig2_a - np.polyval(fit, ts_a)) ** 2) / np.sum((sig2_a - sig2_a.mean()) ** 2)
    )
    vv._init_taichi()
    return res


# ── H1b: poiseuille profile decomposition ────────────────────────────
def poiseuille_decompose(nu, fx=1e-4, steps=10000, nx=40, ny=20):
    """Fit u(y) = A*y*(H-y) + C on interior nodes.

    A reads the curvature -> nu_eff = fx/(2A). C reads a uniform offset
    (effective wall slip). u_max error splits accordingly.
    """
    from LBM.util.flag import BC_FLOW

    s = vv._new_solver(f"probe_poid_{nu:.4f}", nx, ny)
    s.set_BC(0, BC_FLOW.periodic)
    s.set_BC(1, BC_FLOW.periodic)
    s.set_BC(2, BC_FLOW.wall)
    s.set_BC(3, BC_FLOW.wall)
    s.set_viscosity(nu)
    s.ext_f[None] = [fx, 0.0, 0.0]
    s.init_simulation()
    for _ in range(steps):
        s.step()
    prof = s.v.to_numpy()[nx // 2, :, 0, 0]
    y = np.arange(ny, dtype=np.float64)
    H = ny - 1
    m = (y > 0) & (y < H)
    M = np.vstack([y[m] * (H - y[m]), np.ones(m.sum())]).T
    (A, C), res, *_ = np.linalg.lstsq(M, prof[m], rcond=None)
    A_th = fx / (2.0 * nu)
    umax_th = fx * H * H / (8.0 * nu)
    vv._init_taichi()
    return {
        "nu": nu,
        "A_over_Ath": A / A_th,
        "nu_eff": fx / (2.0 * A),
        "C": float(C),
        "C_over_umax": float(C / umax_th),
        "u_wall": (float(prof[0]), float(prof[-1])),
        "umax_err_pct": (prof.max() - umax_th) / umax_th * 100.0,
        "shape_resid": float(np.abs(M @ [A, C] - prof[m]).max()),
    }


def main():
    print("=== H1b: poiseuille profile decomposition (curvature vs offset) ===")
    for nu in (0.02, 0.0375, 0.075, 0.1):
        r = poiseuille_decompose(nu)
        print(
            f"nu={r['nu']:.4f}  A/A_th={r['A_over_Ath']:.6f}"
            f"  nu_eff={r['nu_eff']:.6f} (ratio {r['nu_eff'] / nu:.6f})"
            f"  C={r['C']:+.3e} ({r['C_over_umax']:+.4%} of u_max)"
            f"  u_wall=({r['u_wall'][0]:+.2e},{r['u_wall'][1]:+.2e})"
            f"  umax_err={r['umax_err_pct']:+.4f}%"
            f"  shape_resid={r['shape_resid']:.2e}"
        )

    print("\n=== H1: poiseuille u_max error vs fx (compressibility test) ===")
    base = None
    for fx in (1e-4, 5e-5, 2.5e-5):
        r = poiseuille_at(fx)
        if base is None:
            base = r["err_pct"]
        scaled = r["err_pct"] / base
        quad = (r["fx"] / 1e-4) ** 2
        print(
            f"fx={r['fx']:.2e}  u_max={r['umax']:.6f} (th {r['umax_th']:.6f})"
            f"  err={r['err_pct']:+.4f}%  Ma={r['Ma']:.4f}"
            f"  err/err0={scaled:.4f} (fx^2 predicts {quad:.4f})"
            f"  rho_drop={r['rho_drop']}"
        )

    print("\n=== H2: diffusion D — moment (wrap-sensitive) vs Fourier (exact) ===")
    r = diffusion_probe()
    print(f"d_set={r['d_set']}")
    print(
        f"moment D  full window : {r['moment_D_full']:.6f}"
        f"  (ratio {r['moment_D_full'] / r['d_set']:.4f},"
        f"  R2 {r['r2_moment_full']:.4f})"
    )
    print(
        f"moment D  t<=800      : {r['moment_D_800']:.6f}"
        f"  (ratio {r['moment_D_800'] / r['d_set']:.4f})"
    )
    print(
        f"moment D  t<=600      : {r['moment_D_600']:.6f}"
        f"  (ratio {r['moment_D_600'] / r['d_set']:.4f})"
    )
    print(
        f"fourier D full window : {r['fourier_D_full']:.6f}"
        f"  (ratio {r['fourier_D_full'] / r['d_set']:.4f})"
    )
    print(
        f"fourier D t<=600      : {r['fourier_D_short']:.6f}"
        f"  (ratio {r['fourier_D_short'] / r['d_set']:.4f})"
    )
    print(f"sig2(t) trace: {[f'{v:.2f}' for v in r['sig2_full']]}")


if __name__ == "__main__":
    main()

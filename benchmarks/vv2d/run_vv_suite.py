"""Paper-grade 2D V&V suite for the LBM solver (verification & validation).

Five classic cases, each judged against an exact solution or an authoritative
benchmark, producing JSON metrics + publication-style figures:

  1. poiseuille   — periodic channel, body-force driven; AB BGK & MRT
                    profiles vs the analytic parabola (code verification).
  2. cavity       — lid-driven cavity Re=100 vs Ghia, Ghia & Shin (1982),
                    JCP 48: the canonical benchmark (validation).
  3. cylinder     — vortex shedding Re=100; Strouhal number vs the
                    literature band 0.164-0.166 (validation).
  4. taylor_green — periodic Taylor-Green vortex; viscous energy-decay rate
                    vs the analytic e^{-4 nu k^2 t} law (code verification).
  5. diffusion    — Gaussian blob; measured D vs the set diffusivity
                    (sigma^2(t) = sigma0^2 + 4 D t) (code verification).

Usage:
    .venv/Scripts/python.exe benchmarks/vv2d/run_vv_suite.py [--cases ...]

Outputs (next to this script):
    results/<case>.json   numeric metrics
    figs/<case>.png       publication-style figure (dpi=200)
    RESULTS.md            summary table (regenerated on every run)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))

import numpy as np  # noqa: E402

OUT = Path(__file__).resolve().parent
FIGS = OUT / "figs"
RESULTS = OUT / "metrics"
LIT_ST = (0.164, 0.166)  # cylinder Re=100 literature band


def _init_taichi(fp="f64"):
    import taichi as ti

    ti.init(arch=ti.cpu, default_fp=ti.f64 if fp == "f64" else ti.f32)


def _new_solver(name, nx, ny, dx=1.0, dt=1.0, cm=None, sm=None, fp="f64",
                thermal=False):
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    _init_taichi(fp)
    if isinstance(cm, str):
        cm = (COLLISION_MODEL.MRT if cm == "mrt" else COLLISION_MODEL.BGK)
    if isinstance(sm, str):
        sm = {"ab": STREAMING_MODEL.AB, "aa": STREAMING_MODEL.AA,
              "et": STREAMING_MODEL.ET, "slbm": STREAMING_MODEL.SLBM}[sm]
    s = LBM2DSolver(
        nx * dx, ny * dx, 1.0, dx, dt, name=name,
        isThermal=thermal, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=sm or STREAMING_MODEL.AB,
        collision_model=cm or COLLISION_MODEL.BGK,
    )
    s._allocate_fields()  # MRT rates etc. — registry is not auto-applied on direct construction
    return s


def _fig_ax(figsize=(5.2, 3.9)):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=figsize, constrained_layout=True)
    return fig, ax


def _save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    path = FIGS / f"{name}.png"
    fig.savefig(path, dpi=200)
    return path


# ── 1. Poiseuille ───────────────────────────────────────────────────
def case_poiseuille(steps=10000, nx=40, ny=20, fx=1e-4, nu=0.0375):
    """Body-force channel, periodic x, NEE walls (AB BGK & MRT).

    Amplitude metric uses the FITTED parabola vertex, not the raw node max:
    with H odd the vertex sits between nodes, so the node max alone reads
    -1/H^2 = -0.28% low as a pure sampling convention (probe-verified:
    fitted-vertex error -0.004% BGK / -0.05% MRT with the second-order wall,
    scripts/experiments/2d_vv_wall_ab.py). The json also carries the raw
    node-max error and the fitted uniform offset C (wall-closure residual)
    for traceability. Wall closure is the Guo second-order fneq
    extrapolation (set_nee_wall_second_order): the default first-order
    closure leaves a -0.86% uniform downshift at this H
    (2d_nee_wall_root_cause_2026-09-15.md section 5).
    """
    from LBM.util.flag import BC_FLOW

    res = {}
    fig, ax = _fig_ax()
    y = np.arange(ny)
    # NODE-based grid: walls sit on grid rows j=0/ny-1 (AGENTS "on-grid walls"),
    # channel height H = ny-1; analytic parabola sampled at the same nodes.
    ys = y / (ny - 1)
    H = ny - 1
    ana = 4.0 * ys * (1.0 - ys)
    ax.plot(ys, ana, "k--", lw=1.4, label="analytic")
    for cm_name, marker in (("bgk", "o"), ("mrt", "s")):
        s = _new_solver(f"vv_poi_{cm_name}", nx, ny, cm=cm_name)
        s.set_BC(0, BC_FLOW.periodic)
        s.set_BC(1, BC_FLOW.periodic)
        s.set_BC(2, BC_FLOW.wall)
        s.set_BC(3, BC_FLOW.wall)
        s.set_viscosity(nu)
        if cm_name == "mrt":
            s.setup_mrt_rates(s_magic=1.0)
        s.set_nee_wall_second_order(True)
        s.ext_f[None] = [fx, 0.0, 0.0]
        s.init_simulation()
        for _ in range(steps):
            s.step()
        ux = s.v.to_numpy()[:, :, 0, 0]
        prof = ux[nx // 2, :]
        prof_n = prof / prof.max()
        r2 = 1 - np.sum((prof_n - ana) ** 2) / np.sum((ana - ana.mean()) ** 2)
        nu_lu = nu  # dx=dt=1
        umax_th = fx * H * H / (8.0 * nu_lu)
        # fitted parabola u = A*y*(H-y) + C on interior nodes; the vertex
        # amplitude A*H^2/4 + C is the continuum u_max the discrete field
        # represents (node max additionally carries the -1/H^2 convention)
        yi = np.arange(ny, dtype=np.float64)
        mi = (yi > 0) & (yi < H)
        Mfit = np.vstack([yi[mi] * (H - yi[mi]),
                          np.ones(int(mi.sum()))]).T
        (A_fit, C_fit), *_ = np.linalg.lstsq(Mfit, prof[mi], rcond=None)
        umax_fit = A_fit * H * H / 4.0 + C_fit
        res[cm_name.upper()] = {
            "R2": float(r2),
            "umax_err_pct": float((umax_fit - umax_th) / umax_th * 100.0),
            "umax_node_err_pct": float(
                (prof.max() - umax_th) / umax_th * 100.0),
            "curvature_err_pct": float(
                (A_fit / (fx / (2.0 * nu)) - 1.0) * 100.0),
            "uniform_offset_pct": float(C_fit / umax_th * 100.0),
        }
        ax.plot(ys, prof_n, marker, ms=4, mfc="none",
                label=f"{cm_name.upper()} (R²={r2:.6f}, $u_{{max}}$ err {res[cm_name.upper()]['umax_err_pct']:+.3f}%)")
    ax.set_xlabel("$y/H$")
    ax.set_ylabel("$u/u_{max}$")
    ax.set_title("Poiseuille channel (body-force driven, periodic)")
    ax.legend(fontsize=8)
    path = _save(fig, "poiseuille")
    res["_fig"] = str(path)
    return res


# ── 2. Lid-driven cavity vs Ghia et al. (1982) ──────────────────────
GHIA_RE100 = (
    [(0.0000, 0.00000), (0.0547, -0.03717), (0.0625, -0.04192), (0.0703, -0.04775),
     (0.1016, -0.06434), (0.1719, -0.10150), (0.2813, -0.15662), (0.4531, -0.21090),
     (0.5000, -0.20581), (0.6172, -0.13641), (0.7344, 0.00332), (0.8516, 0.23151),
     (0.9531, 0.68717), (0.9609, 0.73722), (0.9688, 0.78871), (0.9766, 0.84123),
     (1.0000, 1.00000)]
)


def case_cavity(n=101, u_lid=0.1, steps=100000):
    from LBM.util.flag import BC_FLOW

    nu = u_lid * n / 100.0  # Re = 100, L = n LU
    s = _new_solver("vv_cavity", n, n)
    s.visco[None] = nu
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.wall)
    s.set_v_BC_value(3, [u_lid, 0.0, 0.0])
    # Same wall closure as the poiseuille panel (suite consistency; A/B in
    # scripts/experiments/2d_vv_wall_ab.py): max|du| 0.0411 -> 0.0402,
    # u_min unchanged — the Ghia gap here is grid resolution, not the wall.
    s.set_nee_wall_second_order(True)
    s.init_kernel()
    snap = None
    for t in range(1, steps + 1):
        s.step()
        if t == steps // 2:
            snap = s.v.to_numpy()[:, :, 0, 0].copy()
    ux = s.v.to_numpy()[:, :, 0, 0]
    drift = float(np.abs(ux - snap).max())
    prof = ux[n // 2, :] / u_lid
    ys = (np.arange(n) + 0.5) / n
    gy = np.array([p[0] for p in GHIA_RE100])
    gu = np.array([p[1] for p in GHIA_RE100])
    interp = np.interp(gy, ys, prof)
    err = np.abs(interp - gu)

    fig, ax = _fig_ax()
    ax.plot(prof, ys, "-", lw=1.6, label=f"LBM2D {n}×{n}, Re=100")
    ax.plot(gu, gy, "o", ms=5, mfc="none", label="Ghia et al. (1982)")
    ax.axhline(0.4531, color="gray", lw=0.6, ls=":")
    ax.invert_yaxis()
    ax.set_xlabel("$u/u_{lid}$ (vertical centreline)")
    ax.set_ylabel("$y/H$")
    ax.set_title(f"Lid-driven cavity Re=100 — max|Δu|={err.max():.4f}, mean={err.mean():.4f}")
    ax.legend(fontsize=8)
    path = _save(fig, "cavity")
    return {
        "max_abs_du": float(err.max()),
        "mean_abs_du": float(err.mean()),
        "umin": float(prof.min()),
        "ghia_umin": -0.21090,
        "steady_drift_halfway": drift,
        "_fig": str(path),
    }


# ── 3. Cylinder vortex shedding Re=100 (Strouhal) ───────────────────
def case_cylinder(nx=400, ny=200, d_p=20, u_in=0.1, steps=58000, t_dev=10000,
                  fp="f32"):
    from LBM.util.flag import BC_FLOW

    # f32 on purpose: shedding needs round-off noise to seed the instability
    # of the exactly-symmetric initial state (f64 stays symmetric ≈ forever,
    # probe signal ~1e-16 → no shedding within 58k steps, measured 2026-09-17).
    nu = u_in * d_p / 100.0
    s = _new_solver("vv_cyl", nx, ny, fp=fp)
    s.visco[None] = nu
    s.init_python()
    s.set_BC(0, BC_FLOW.inlet)
    s.set_v_BC_value(0, [u_in, 0.0, 0.0])
    s.set_BC(1, BC_FLOW.outlet)
    s.set_rho_BC_value(1, 1.0)
    s.set_BC(2, BC_FLOW.periodic)
    s.set_BC(3, BC_FLOW.periodic)
    cx, cy = 4 * d_p + 2.0, ny / 2.0
    xx = np.arange(nx, dtype=np.float64) + 0.5
    yy = np.arange(ny, dtype=np.float64) + 0.5
    X, Y = np.meshgrid(xx, yy, indexing="ij")
    solid = ((X - cx) ** 2 + (Y - cy) ** 2 <= (d_p / 2.0) ** 2).astype(np.float32)[..., None]
    s.init_field(s.solid, solid)
    s.init_kernel()

    probe = (int(4 * d_p + 2 + 2 * d_p), ny // 2)
    sig = []
    for t in range(1, steps + 1):
        s.step()
        if t > t_dev:
            sig.append(float(s.v.to_numpy()[probe[0], probe[1], 0, 1]))
    sig = np.asarray(sig)
    win = max(2, int(0.165 * d_p / u_in * 2))
    sig = sig - np.convolve(sig, np.ones(win) / win, mode="same")
    fft = np.abs(np.fft.rfft(sig))
    freqs = np.fft.rfftfreq(len(sig), d=1.0)
    st_all = freqs * d_p / u_in
    band = (st_all >= 0.10) & (st_all <= 0.30)
    st = float(freqs[band][np.argmax(fft[band])] * d_p / u_in)
    amp = float(fft[band].max())
    times = np.arange(len(sig)) + t_dev + 1

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.6, 3.2), constrained_layout=True)
    a1.plot(times, sig, lw=0.5)
    a1.set_xlabel("$t$ (LU)")
    a1.set_ylabel("$v$ at probe ($x=6D$, wake centreline)")
    a2.plot(st_all, fft, lw=1.2)
    a2.axvspan(*LIT_ST, color="tab:red", alpha=0.15, label=f"literature {LIT_ST}")
    a2.axvline(st, color="k", ls="--", lw=0.9, label=f"LBM2D St={st:.4f}")
    a2.set_xlim(0.0, 0.4)
    a2.set_xlabel("Strouhal number $St=fD/U$")
    a2.set_ylabel("$|FFT|$")
    a2.set_title(f"Cylinder Re=100 ({nx}×{ny}, blockage {d_p/ny:.0%})")
    a2.legend(fontsize=8)
    path = _save(fig, "cylinder")
    return {
        "st": st,
        "literature_band": list(LIT_ST),
        "st_err_pct_vs_mid": float((st - 0.165) / 0.165 * 100.0),
        "peak_amplitude": amp,
        "sample_seconds": float(len(sig)),
        "_fig": str(path),
    }


# ── 4. Taylor-Green vortex (viscous decay) ──────────────────────────
def case_taylor_green(n=64, u0=0.05, nu=0.052, steps=2000, sample_every=20):
    from LBM.util.flag import BC_FLOW

    s = _new_solver("vv_tg", n, n)
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    s.visco[None] = nu
    x = (np.arange(n) + 0.5) / n * 2.0 * np.pi
    X, Y = np.meshgrid(x, x, indexing="ij")
    s.v.from_numpy(
        np.stack([u0 * np.cos(X) * np.sin(Y),
                  -u0 * np.sin(X) * np.cos(Y),
                  np.zeros_like(X)], axis=-1).astype(np.float32)[..., None, :]
    )
    s.init_kernel()

    k_phys = 2.0 * np.pi / n  # one full wavelength across the domain (LU^-1)
    ts, e_meas = [0], [0.5 * float((s.v.to_numpy()[..., :2] ** 2).sum())]
    e0 = e_meas[0]
    for t in range(1, steps + 1):
        s.step()
        if t % sample_every == 0:
            ts.append(t)
            e_meas.append(0.5 * float((s.v.to_numpy()[..., :2] ** 2).sum()))

    # Fourier mode: amplitude e^{-nu (kx^2+ky^2) t}, kx=ky=k_phys
    # → energy e^{-4 nu k_phys^2 t}
    rate_ana = -4.0 * nu * k_phys * k_phys
    e_ana = e0 * np.exp(rate_ana * np.asarray(ts))
    fit = np.polyfit(ts, np.log(e_meas), 1)

    fig, ax = _fig_ax()
    ax.semilogy(ts, e_meas, "o", ms=4, mfc="none", label="LBM2D (AB BGK)")
    ax.semilogy(ts, e_ana, "k--", lw=1.3,
                label=f"analytic $e^{{-4\\nu k^2 t}}$ (slope {rate_ana:.5f})")
    ax.set_xlabel("$t$ (LU)")
    ax.set_ylabel("$E(t)$")
    ax.set_title(f"Taylor–Green vortex {n}×{n}, ν={nu} — fitted slope {fit[0]:.5f}")
    ax.legend(fontsize=8)
    path = _save(fig, "taylor_green")
    return {
        "decay_rate_fit": float(fit[0]),
        "decay_rate_analytic": float(rate_ana),
        "rate_err_pct": float((fit[0] - rate_ana) / rate_ana * 100.0),
        "n_samples": len(ts),
        "_fig": str(path),
    }


# ── 5. Diffusion (Gaussian blob) ────────────────────────────────────
def case_diffusion(n=48, d_set=0.01, steps=1500, sigma0=3.0):
    from LBM.util.flag import BC_FLOW

    s = _new_solver("vv_diff", n, n, fp="f32", thermal=True)
    s.init_python()
    for b in range(4):
        s.set_BC(b, BC_FLOW.periodic)
    s.set_fluid_thermal_diff(d_set)
    x = np.arange(n, dtype=np.float64) + 0.5
    X, Y = np.meshgrid(x, x, indexing="ij")
    blob = np.exp(-((X - n / 2) ** 2 + (Y - n / 2) ** 2) / (2 * sigma0**2))
    s.init_field(s.TF.S, blob.astype(np.float32)[..., None])
    s.init_kernel()

    # sigma^2 is the TOTAL 2D second moment (sigma_x^2 + sigma_y^2); the t=0
    # value must come from the same formula as every later sample (2*sigma0^2
    # for the isotropic Gaussian). Seeding sigma0^2 here halved the leftmost
    # fit point and tilted the LSQ slope up +5% — the phantom D-ratio 1.051
    # of the 2026-09-18 suite run (root cause: probe
    # scripts/experiments/2d_vv_residual_probe.py; solver D verified clean,
    # Fourier fundamental-mode cross-check 1.003).
    f0 = s.TF.S.to_numpy().astype(np.float64)[..., 0]
    ts, sig2 = [0], [float(((f0 * (X - n / 2) ** 2).sum()
                           + (f0 * (Y - n / 2) ** 2).sum()) / f0.sum())]
    for t in range(1, steps + 1):
        s.step()
        if t % 100 == 0:
            f = s.TF.S.to_numpy().astype(np.float64)[..., 0]
            m = f.sum()
            sig2.append(float(((f * (X - n / 2) ** 2).sum()
                               + (f * (Y - n / 2) ** 2).sum()) / m))
            ts.append(t)
    fit = np.polyfit(ts, sig2, 1)
    d_meas = fit[0] / 4.0

    fig, ax = _fig_ax()
    ax.plot(ts, sig2, "o", ms=4, mfc="none", label="LBM2D")
    ax.plot(ts, np.polyval(fit, ts), "k--", lw=1.2,
            label=f"fit: D={d_meas:.5f} (set {d_set})")
    ax.set_xlabel("$t$ (LU)")
    ax.set_ylabel(r"$\sigma^2(t)$")
    ax.set_title(f"Diffusion of a Gaussian blob — D ratio {d_meas/d_set:.4f}")
    ax.legend(fontsize=8)
    path = _save(fig, "diffusion")
    return {
        "d_set": d_set,
        "d_meas": float(d_meas),
        "d_ratio": float(d_meas / d_set),
        "r2_sigma_linear": float(
            1 - np.sum((sig2 - np.polyval(fit, ts)) ** 2)
            / np.sum((np.asarray(sig2) - np.mean(sig2)) ** 2)),
        "_fig": str(path),
    }


CASES = {
    "poiseuille": case_poiseuille,
    "cavity": case_cavity,
    "cylinder": case_cylinder,
    "taylor_green": case_taylor_green,
    "diffusion": case_diffusion,
}


def write_results_md(all_res):
    lines = [
        "# 2D V&V suite — summary",
        "",
        "Regenerated by `benchmarks/vv2d/run_vv_suite.py`; figures in `figs/`,",
        "raw metrics in `metrics/`.",
        "",
        "| case | judge | metric | value |",
        "|---|---|---|---|",
    ]
    r = all_res
    lines.append(f"| poiseuille | analytic parabola | R² (BGK / MRT) | "
                 f"{r['poiseuille']['BGK']['R2']:.6f} / {r['poiseuille']['MRT']['R2']:.6f} |")
    lines.append(f"| poiseuille | analytic u_max (fitted vertex) | error | "
                 f"{r['poiseuille']['BGK']['umax_err_pct']:+.3f}% / "
                 f"{r['poiseuille']['MRT']['umax_err_pct']:+.3f}% |")
    lines.append(f"| cavity | Ghia et al. 1982 | max\\|Δu\\| (17 pts) | "
                 f"{r['cavity']['max_abs_du']:.4f} (u_min {r['cavity']['umin']:.3f} "
                 f"vs −0.21090) |")
    lines.append(f"| cylinder | literature St 0.164–0.166 | St (err vs 0.165) | "
                 f"{r['cylinder']['st']:.4f} ({r['cylinder']['st_err_pct_vs_mid']:+.2f}%) |")
    lines.append(f"| taylor_green | analytic decay −4νk² | rate error | "
                 f"{r['taylor_green']['rate_err_pct']:+.2f}% |")
    lines.append(f"| diffusion | set D | D ratio | {r['diffusion']['d_ratio']:.4f} |")
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", nargs="+", default=list(CASES),
                    choices=list(CASES))
    args = ap.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    all_res = {}
    # Seed from previous runs so partial reruns still regenerate RESULTS.md.
    for name in CASES:
        prior = RESULTS / f"{name}.json"
        if prior.exists() and name not in args.cases:
            all_res[name] = json.loads(prior.read_text(encoding="utf-8"))
    for name in args.cases:
        print(f"\n=== [{name}] running ===", flush=True)
        res = CASES[name]()
        res.pop("_fig", None)
        (RESULTS / f"{name}.json").write_text(
            json.dumps(res, indent=1), encoding="utf-8")
        all_res[name] = res
        print(f"=== [{name}] {json.dumps(res, default=str)[:400]}", flush=True)
    if len(all_res) == len(CASES):
        write_results_md(all_res)
        print("\nRESULTS.md written (full suite).")


if __name__ == "__main__":
    main()

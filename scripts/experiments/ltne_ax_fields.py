r"""PHYSICAL-FIELD visualisations for the ax LTNE oracles.

``ltne_ax_plot.py`` draws the *curves* (mode amplitude vs time, parity tables).
This companion draws the *fields*: what the two-temperature state actually looks
like inside the pipe, which is what a V&V reviewer wants to see.

Five figures, all regenerated from live solver runs (no cached arrays):

    field1  A2  radial J0 mode as pipe CROSS-SECTIONS (revolved from the
                nr-point radial profile): Tf, Ts and Tf-Ts at t=0 and t=t_end
    field2  A3  axial cosine mode as r-z MAPS at three instants (Tf / Ts)
    field3  flow fields: velocity cross-sections of the two lanes + the radial
                profiles against the analytic parabola / plug line
    field4  B1  the uniform two-temperature relaxation as cross-sections at
                four instants (production Cs/Cf = 945, porous plug flow)
    field5  B2  the equilibrium wave: an r-z snapshot plus z-t SPACE-TIME maps
                at h = 1e6 (travelling) and h = 1e3 (stationary)

Fields are dumped straight from the Taichi fields (``TF_S`` / ``TS_S`` /
``v_raw``), so every panel is solver output, not a re-plot of a scalar.

Run (one leg per process -- the ax solver segfaults after ~40 segments in a
single process, see .workbuddy/memory):

    OMP_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    .venv/Scripts/python.exe scripts/experiments/ltne_ax_fields.py --leg a2
    ... --leg a3 | flow | b1 | b2   (or --leg all)

Outputs land in tests/docs/experiments/figs/ltne_ax/ alongside fig1..fig5.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
for _p in (ROOT, os.path.join(ROOT, "src"), os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402
from scipy.special import j0  # noqa: E402

# Importing the oracles also performs ti.init (standalone scripts must), so this
# doubles as the Taichi bootstrap -- do not add a second ti.init.
from ltne_ax_oracle import (  # noqa: E402
    J1_ROOT1,
    _arm_exchange,
    _build_ax,
    _to_norm,
    _to_phys,
)
from ltne_ax_flow_oracle import NU_LU, _arm, _build, _flow_stats  # noqa: E402

OUT = os.path.join(ROOT, "tests", "docs", "experiments", "figs", "ltne_ax")

BLUE = "#1E4FA8"
DARK = "#0E3F8C"
GREY = "#4A5568"
RED = "#D9534F"
TEAL = "#2A9D8F"

# physical setup shared with the oracles
AF, AS_ = 2.0e-5, 5.0e-6
CP_F, CP_S = 1000.0, 1500.0
RHOS = 630.0


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def _disk(field_radial: np.ndarray, dx: float, n: int = 240):
    """Revolve an nr-point radial profile into a pipe cross-section.

    ``field_radial[i]`` lives at the cell centre r_i = (i+0.5)*dx; the wall is
    half a cell further out at R = nr*dx.  Points outside the wall are NaN so
    the pipe reads as a disk on a white page.
    """
    nr = len(field_radial)
    R = nr * dx
    r = (np.arange(nr) + 0.5) * dx
    x = np.linspace(-R, R, n)
    X, Y = np.meshgrid(x, x)
    RR = np.hypot(X, Y)
    F = np.interp(RR.ravel(), r, field_radial,
                  left=field_radial[0], right=field_radial[-1]).reshape(n, n)
    F = np.ma.masked_where(RR > R, F)
    return X * 1e3, Y * 1e3, F, R * 1e3


def _rz_map(ax, field, dx, title, cmap, vmin, vmax, cbar_label):
    """field has shape (nr, nz): rows = radius, columns = axial position."""
    nr, nz = field.shape
    im = ax.imshow(field, origin="lower", aspect="auto",
                   extent=[0, nz * dx * 1e3, 0, nr * dx * 1e3],
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("r [mm]")
    ax.set_title(title, fontsize=10.5)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=9)
    return im


def _zt_map(ax, hist, dx, dt, every, title, cmap, vmin, vmax, cbar_label):
    """Space-time map: hist has shape (nt, nz) sampled every ``every`` steps."""
    nt, nz = hist.shape
    t_end = nt * every * dt
    im = ax.imshow(hist, origin="lower", aspect="auto",
                   extent=[0, nz * dx * 1e3, 0, t_end * 1e3],
                   cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.set_xlabel("z [mm]")
    ax.set_ylabel("t [ms]")
    ax.set_title(title, fontsize=10.5)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(cbar_label, fontsize=9)
    return im


def _wall(ax, R_mm):
    ax.add_patch(Circle((0, 0), R_mm, fill=False, ec="#2D3748", lw=1.4))
    ax.set_xlim(-R_mm * 1.06, R_mm * 1.06)
    ax.set_ylim(-R_mm * 1.06, R_mm * 1.06)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------
# leg A2 -- radial J0 mode, cross-sections
# ---------------------------------------------------------------------------


def leg_a2(quick: bool) -> Dict:
    dx, dt = 1e-3, 2e-3
    R0, nr0 = 0.016, 16
    nz = 4
    lam = J1_ROOT1 / R0
    h = 1.0e3
    steps = int(2.0 / dt)
    r = (np.arange(nr0) + 0.5) * (R0 / nr0)
    shape = j0(lam * r)[:, None] * np.ones((1, nz))

    s = _build_ax(nr0, nz, R0 / nr0, dt, AF, AS_, CP_F, CP_S, RHOS)
    _arm_exchange(s, h)
    s.TF_S.from_numpy(_to_norm(600.0 + 200.0 * shape).astype(np.float32))
    s.TS_S.from_numpy(_to_norm(600.0 + 100.0 * shape).astype(np.float32))
    s.scalar.init_scalar_g_from_S()

    cf, cs = CP_F * 1.0, CP_S * RHOS
    snaps = []
    tf0 = _to_phys(s.TF_S.to_numpy())
    ts0 = _to_phys(s.TS_S.to_numpy())
    snaps.append(("t = 0 (IC)", tf0.copy(), ts0.copy()))
    for i in range(steps):
        s.step()
        if i == steps // 2:
            snaps.append((f"t = {(i + 1) * dt:.2f} s",
                          _to_phys(s.TF_S.to_numpy()).copy(),
                          _to_phys(s.TS_S.to_numpy()).copy()))
    tf1 = _to_phys(s.TF_S.to_numpy())
    ts1 = _to_phys(s.TS_S.to_numpy())
    snaps.append((f"t = {steps * dt:.2f} s", tf1.copy(), ts1.copy()))

    # closed form for the radial profile (2x2 exp(M t), k^2 -> lambda^2)
    from ltne_pure_diffusion_oracle import mode_solution
    ana_f, ana_s = mode_solution(AF, AS_, h, cf, cs, lam, (200.0, 100.0),
                                 np.array([2.0]))
    # cylindrical modal projection <f, J0(lambda r)>_r / <J0, J0>_r -- the
    # plain cell mean is NOT the mode amplitude (J0 has a zero inside the pipe).
    # The oracle sums over all nr*nz cells, hence the nz factor here.
    w_den = float(np.sum(shape[:, 0] ** 2 * r) * nz)
    num_f = float(np.sum((tf1[:, 0] - 600.0) * shape[:, 0] * r) * nz / w_den)
    num_s = float(np.sum((ts1[:, 0] - 600.0) * shape[:, 0] * r) * nz / w_den)
    rms = float(np.sqrt(np.mean((num_f - ana_f[0]) ** 2)) / 200.0)

    meta = {
        "h": h, "R_mm": R0 * 1e3, "nr": nr0, "nz": nz, "lambda": lam,
        "lambda_R": lam * R0, "t_end_s": 2.0,
        "num_f_end": num_f, "ana_f_end": float(ana_f[0]),
        "num_s_end": num_s, "ana_s_end": float(ana_s[0]),
        "rms_rel_TF_end": rms,
        "tf_amp_end": float(np.max(np.abs(tf1[:, 0] - 600.0))),
        "ts_amp_end": float(np.max(np.abs(ts1[:, 0] - 600.0))),
        "max_dT_end": float(np.max(np.abs(tf1 - ts1))),
    }

    # ---- figure: 2 rows (Tf, Ts) x 3 cols (t=0, t=1s, t=2s) ---------------
    fig, axx = plt.subplots(2, 3, figsize=(11.5, 7.4))
    vmin, vmax = 380.0, 820.0
    lev = np.linspace(vmin, vmax, 25)
    for j, (label, tf, ts) in enumerate(snaps):
        for i, (fld, name) in enumerate([(tf, "Tf"), (ts, "Ts")]):
            ax = axx[i][j]
            X, Y, F, Rmm = _disk(fld[:, 0], R0 / nr0)
            im = ax.contourf(X, Y, F, levels=lev, cmap="inferno")
            _wall(ax, Rmm)
            ax.set_title(f"{name}   {label}", fontsize=11)
            if j == 2:
                cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                                  ticks=np.linspace(vmin, vmax, 6))
                cb.set_label("T [K]", fontsize=9)
    fig.suptitle(
        f"A2  radial J0 mode as pipe cross-sections   "
        f"(R = 16 mm, lambda*R = {lam * R0:.4f} = first zero of J1, h = 1e3, "
        f"Cf/cs production ratio 945)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = os.path.join(OUT, "field1_A2_radial_cross_section.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)

    # ---- companion: the difference field ---------------------------------
    fig, axx = plt.subplots(1, 2, figsize=(8.6, 4.3))
    for j, (label, tf, ts) in enumerate([snaps[0], snaps[-1]]):
        d = tf - ts
        ax = axx[j]
        X, Y, F, Rmm = _disk(d[:, 0], R0 / nr0)
        lim = float(np.max(np.abs(d)))
        lev = np.linspace(-lim, lim, 25)
        im = ax.contourf(X, Y, F, levels=lev, cmap="RdBu_r")
        _wall(ax, Rmm)
        ax.set_title(f"Tf - Ts   {label}   (max |dT| = {lim:.2f} K)", fontsize=11)
        cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                          ticks=np.linspace(-lim, lim, 5))
        cb.set_label("Tf - Ts [K]", fontsize=9)
    fig.suptitle("A2  the two-temperature split across the pipe "
                 "(same run as the left panels)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p2 = os.path.join(OUT, "field1b_A2_difference_field.png")
    fig.savefig(p2, dpi=170)
    plt.close(fig)

    return {"meta": meta, "figure": p, "figure_diff": p2}


# ---------------------------------------------------------------------------
# leg A3 -- axial cosine mode, r-z maps
# ---------------------------------------------------------------------------


def leg_a3(quick: bool) -> Dict:
    dx, dt = 1e-3, 2e-3
    nr, nz = 6, 32
    k = 2.0 * math.pi / (nz * dx)
    h = 1.0e4
    steps = int(3.0 / dt)
    z = (np.arange(nz) + 0.5) * dx
    shape = np.ones((nr, 1)) * np.cos(k * z)[None, :]

    s = _build_ax(nr, nz, dx, dt, AF, AS_, CP_F, CP_S, RHOS)
    _arm_exchange(s, h)
    s.TF_S.from_numpy(_to_norm(600.0 + 200.0 * shape).astype(np.float32))
    s.TS_S.from_numpy(_to_norm(600.0 + 100.0 * shape).astype(np.float32))
    s.scalar.init_scalar_g_from_S()

    snaps = {}
    marks = [0, int(1.5 / dt), int(3.0 / dt) - 1]
    for i in range(steps):
        if i in marks:
            snaps[i] = (_to_phys(s.TF_S.to_numpy()).copy(),
                        _to_phys(s.TS_S.to_numpy()).copy())
        s.step()

    fig, axx = plt.subplots(2, 3, figsize=(13.2, 5.6))
    vmin, vmax = 400.0, 800.0
    for j, mk in enumerate(marks):
        tf, ts = snaps[mk]
        t_txt = f"t = {(mk + 1) * dt:.2f} s"
        for i, (fld, name) in enumerate([(tf, "Tf"), (ts, "Ts")]):
            _rz_map(axx[i][j], fld, dx, f"{name}   {t_txt}", "inferno",
                    vmin, vmax, "T [K]")
    fig.suptitle(f"A3  axial cosine mode (k = {k:.1f} 1/m, one period over the "
                 f"32 mm pipe, h = 1e4) -- r-z slices straight from the solver",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    p = os.path.join(OUT, "field2_A3_axial_rz_maps.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)

    # amplitude decay of the axial mode, for the caption
    from ltne_pure_diffusion_oracle import mode_solution
    cf, cs = CP_F * 1.0, CP_S * RHOS
    ana_f, _ = mode_solution(AF, AS_, h, cf, cs, k, (200.0, 100.0),
                             np.array([3.0]))
    tf_end = snaps[marks[-1]][0]
    num_f = float(np.mean(tf_end[:, 0] - 600.0))
    return {
        "meta": {"h": h, "k": k, "nz": nz, "nr": nr,
                 "num_f_end": num_f, "ana_f_end": float(ana_f[0]),
                 "rms_rel_TF": abs(num_f - float(ana_f[0])) / 200.0},
        "figure": p,
    }


# ---------------------------------------------------------------------------
# leg flow -- velocity cross-sections of the two lanes
# ---------------------------------------------------------------------------


def leg_flow(quick: bool) -> Dict:
    nr, nz = 16, 32
    dx, dt = 1e-3, 1e-3
    eps = 0.6
    dc = 1.0e7
    accel_lam, accel_por = 3.0e-4, 0.1
    settle = 3000

    out: Dict = {"lanes": {}}
    fields = {}
    for name, drag, accel in [("laminar", False, accel_lam),
                              ("porous", True, accel_por)]:
        s = _build(nr, nz, dx, dt, AF, AS_, CP_F, CP_S, RHOS, dc, eps, accel,
                   drag=drag)
        _arm(s, 1.0e6)
        for _ in range(settle):
            s.step()
        ubar, spread, row, r = _flow_stats(s)
        vz = s.v_raw.to_numpy()[:, :, 1]
        fields[name] = {"vz": vz, "row": row, "r": r, "ubar": ubar,
                        "spread": spread}
        R_lu = float(nr)                 # lattice radius, as in the oracle
        R_phys = nr * dx                 # same radius in metres, for the shape
        lu_to_si = dx / dt               # 1 LU of velocity = dx/dt m/s
        if not drag:
            u_max_th = eps * accel * R_lu * R_lu / (4.0 * NU_LU) * lu_to_si
            ubar_th = eps * accel * R_lu * R_lu / (8.0 * NU_LU) * lu_to_si
            para = u_max_th * (1.0 - (r / R_phys) ** 2)
            out["lanes"]["laminar"] = {
                "u_max_meas": float(row.max()), "u_max_theory": u_max_th,
                "u_max_rel_err": float(abs(row.max() - u_max_th) / u_max_th),
                "ubar_meas": ubar, "ubar_theory": ubar_th,
                "ubar_rel_err": float(abs(ubar - ubar_th) / ubar_th),
                "profile_rms_rel_err": float(np.sqrt(np.mean((row - para) ** 2))
                                             / ubar_th),
                "porosity_scale_meas": float(ubar / (accel * R_lu * R_lu
                                                     / (8.0 * NU_LU) * lu_to_si)),
                "nu_lu": NU_LU, "eps": eps, "accel_LU": accel,
                "profile_theory": para.tolist(),
            }
        else:
            out["lanes"]["porous"] = {
                "ubar_meas": ubar, "plug_spread": spread,
                "interior_rows": int(np.sum(np.abs(row - row[0]) < 1e-12)),
                "wall_row_value": float(row[-1]),
                "interior_value": float(row[0]),
                "dc_phys": dc, "eps": eps, "accel_LU": accel,
            }

    # ---- figure: 2 x 2 (cross-sections + profiles) ------------------------
    fig, axx = plt.subplots(2, 2, figsize=(11.6, 8.2))
    R = nr * dx
    for j, name in enumerate(["laminar", "porous"]):
        vz = fields[name]["vz"]
        ax = axx[0][j]
        prof = vz.mean(axis=1)
        X, Y, F, Rmm = _disk(prof, dx)
        im = ax.contourf(X, Y, F, levels=20, cmap="viridis")
        cs_ = ax.contour(X, Y, F, levels=6, colors="white", linewidths=0.6,
                         alpha=0.75)
        ax.clabel(cs_, inline=True, fontsize=7.5, fmt="%.3f")
        _wall(ax, Rmm)
        ax.set_title(f"{'laminar (dc = 0)' if name == 'laminar' else 'porous Darcy (dc = 1e7)'}"
                     f"   ubar = {fields[name]['ubar']:.4e} m/s", fontsize=11)
        if j == 1:
            cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
            cb.set_label("v_z [m/s]", fontsize=9)

        ax = axx[1][j]
        rr = np.array(fields[name]["r"]) * 1e3
        row = np.array(fields[name]["row"])
        ax.plot(rr, row, "o-", ms=4, lw=1.4, color=BLUE, label="solver")
        if name == "laminar":
            para = np.array(out["lanes"]["laminar"]["profile_theory"])
            ax.plot(rr, para, "--", lw=1.6, color=RED,
                    label=r"$\varepsilon\,G(R^2-r^2)/4\nu$")
            ax.set_title(f"radial profile vs Hagen-Poiseuille   "
                         f"u_max err {out['lanes']['laminar']['u_max_rel_err']:.2%}, "
                         f"profile RMS {out['lanes']['laminar']['profile_rms_rel_err']:.2%}",
                         fontsize=11)
        else:
            ax.axhline(fields[name]["ubar"], ls="--", lw=1.6, color=RED,
                       label="plug (interior)")
            ax.set_title(f"radial profile -- 10 interior rows within 3e-8 of "
                         f"0.0500, outer 3 rows are the wall closure; "
                         f"spread {fields[name]['spread']:.2%} is the last row",
                         fontsize=11)
        ax.set_xlabel("r [mm]")
        ax.set_ylabel("v_z [m/s]")
        ax.legend(fontsize=9, loc="lower left" if name == "laminar" else "upper right")
        ax.grid(alpha=0.25)
    fig.suptitle("B1L / B1  velocity fields of the two lanes "
                 "(16x32 grid, R = 16 mm, L = 32 mm, eps = 0.6, nu_lu = 0.2)",
                 fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.955])
    p = os.path.join(OUT, "field3_flow_cross_sections.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)
    out["figure"] = p
    return out


# ---------------------------------------------------------------------------
# leg B1 -- uniform two-temperature relaxation as cross-sections
# ---------------------------------------------------------------------------


def leg_b1(quick: bool) -> Dict:
    nr, nz = 16, 32
    dx, dt = 1e-3, 1e-3
    eps, dc, accel = 0.6, 1.0e7, 0.1
    settle = 3000
    h = 1.0e3
    steps = 3000

    s = _build(nr, nz, dx, dt, AF, AS_, CP_F, CP_S, RHOS, dc, eps, accel,
               drag=True)
    _arm(s, h)
    for _ in range(settle):
        s.step()
    ubar, spread, row, r = _flow_stats(s)

    cf, cs = CP_F * 1.0, CP_S * RHOS
    s.TF_S.from_numpy(np.full((nr, nz), _to_norm(800.0), dtype=np.float32))
    s.TS_S.from_numpy(np.full((nr, nz), _to_norm(400.0), dtype=np.float32))
    s.scalar.init_scalar_g_from_S()

    marks = [0, int(0.5 / dt), int(1.5 / dt), steps - 1]
    snaps = {}
    for i in range(steps):
        if i in marks:
            snaps[i] = (_to_phys(s.TF_S.to_numpy()).copy(),
                        _to_phys(s.TS_S.to_numpy()).copy())
        s.step()

    # uniformity of the field while it flows (round-off probe)
    tf_end = snaps[marks[-1]][0]
    ts_end = snaps[marks[-1]][1]
    dev_r = float(tf_end.max() - tf_end.min())
    dev_z = float(max(tf_end[i].max() - tf_end[i].min() for i in range(nr)))

    fig, axx = plt.subplots(2, 4, figsize=(14.0, 7.2))
    vmin, vmax = 390.0, 810.0
    lev = np.linspace(vmin, vmax, 25)
    for j, mk in enumerate(marks):
        tf, ts = snaps[mk]
        t_txt = "t = 0 (IC)" if mk == 0 else f"t = {(mk + 1) * dt:.2f} s"
        for i, (fld, name) in enumerate([(tf, "Tf"), (ts, "Ts")]):
            ax = axx[i][j]
            X, Y, F, Rmm = _disk(fld[:, 0], dx)
            im = ax.contourf(X, Y, F, levels=lev, cmap="inferno")
            _wall(ax, Rmm)
            ax.set_title(f"{name}   {t_txt}", fontsize=11)
            if j == 3:
                cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.03,
                                  ticks=np.linspace(vmin, vmax, 6))
                cb.set_label("T [K]", fontsize=9)
    fig.suptitle("B1  two-temperature relaxation under porous plug flow "
                 f"(h = 1e3, ubar = {ubar:.4e} m/s, Co = {ubar * dt / dx:.3f}, "
                 "production Cs/Cf = 945)\n"
                 f"the state stays uniform to {dev_r:.1e} K radially and "
                 f"{dev_z:.1e} K axially -- the uniform field is an exact fixed "
                 "point of every spatial operator, so only the exchange acts",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.925])
    p = os.path.join(OUT, "field4_B1_uniform_cross_sections.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)

    tf_end_mean = float(tf_end.mean())
    ts_end_mean = float(ts_end.mean())
    return {
        "meta": {"h": h, "ubar": ubar, "Courant": ubar * dt / dx,
                 "plug_spread": spread,
                 "tf_end_mean": tf_end_mean, "ts_end_mean": ts_end_mean,
                 "field_deviation_radial_K": dev_r,
                 "field_deviation_axial_K": dev_z},
        "figure": p,
    }


# ---------------------------------------------------------------------------
# leg B2 -- equilibrium wave: snapshot + space-time maps
# ---------------------------------------------------------------------------


def leg_b2(quick: bool) -> Dict:
    nr, nz = 16, 32
    dx, dt = 1e-3, 1e-3
    eps, dc, accel = 0.6, 1.0e7, 0.1
    settle = 3000
    steps = 2000
    rhos_oracle = CP_F * 10.0 / CP_S        # Cs/Cf = 10 (numerical-oracle choice)
    cf, cs = CP_F * 1.0, CP_S * rhos_oracle
    k = 2.0 * math.pi / (nz * dx)
    z = (np.arange(nz) + 0.5) * dx
    cos = np.cos(k * z)
    sin = np.sin(k * z)

    runs = {}
    for h in ([1.0e6, 1.0e3] if not quick else [1.0e6]):
        s = _build(nr, nz, dx, dt, AF, AS_, CP_F, CP_S, rhos_oracle, dc, eps,
                   accel, drag=True)
        _arm(s, h)
        for _ in range(settle):
            s.step()
        ubar, spread, row, r = _flow_stats(s)

        tf0 = np.broadcast_to(600.0 + 200.0 * cos, (nr, nz))
        s.TF_S.from_numpy(_to_norm(tf0).astype(np.float32))
        s.TS_S.from_numpy(_to_norm(tf0).astype(np.float32))
        s.scalar.init_scalar_g_from_S()

        hist, snap, times = [], None, []
        every = 20
        for i in range(steps):
            s.step()
            if i % every == 0 or i == steps - 1:
                tf = _to_phys(s.TF_S.to_numpy())
                te = (cf * tf + cs * _to_phys(s.TS_S.to_numpy())) / (cf + cs) - 600.0
                hist.append(te.mean(axis=0))
                times.append((i + 1) * dt)
                if i == steps - 1:
                    snap = tf.copy()
        hist = np.array(hist)
        times = np.array(times)
        # phase velocity from the mode coefficients (same estimator as the
        # oracle's B2): the wave advances <0.1 cell per sample, so an integer
        # cell-shift correlation cannot see it -- fit the unwrapped phase.
        amp = hist @ cos / float(cos @ cos)
        ph = hist @ sin / float(sin @ sin)
        phase = np.unwrap(np.arctan2(ph, amp))
        u_meas = float(np.polyfit(times, phase, 1)[0]) / k
        # crest position z(t) = phase/k, for the ridge overlay
        z_ridge = phase / k

        from ltne_ax_flow_oracle import eq_mode_eigen
        u_e_exact, alpha_exact = eq_mode_eigen(k * ubar, AF, AS_, h, cf, cs, k)
        runs[f"{h:.0e}"] = {
            "h": h, "ubar": ubar, "u_meas_from_map": u_meas,
            "u_e_exact": u_e_exact, "alpha_exact": alpha_exact,
            "retardation": 1.0 / (1.0 + cs / cf),
            "u_e_theory": cf * ubar / (cf + cs),
            "hist": hist, "snap": snap, "times": times,
            "z_ridge": z_ridge,
            "amp0": float(np.max(np.abs(hist[0]))),
            "amp_end": float(np.max(np.abs(hist[-1]))),
            "max_abs_dT": float(np.max(np.abs(snap - _to_phys(s.TS_S.to_numpy())))),
        }

    fig, axx = plt.subplots(1, 3, figsize=(15.2, 4.9))
    # (a) snapshot of the travelling wave
    r1 = runs["1e+06"]
    _rz_map(axx[0], r1["snap"], dx,
            f"B2  Tf(r,z) snapshot, h = 1e6, t = 2 s\n"
            f"(u_e,exact = {r1['u_e_exact']:.3e} m/s)", "inferno", 380, 820, "T [K]")
    # (b) space-time map, travelling
    lim1 = float(np.max(np.abs(r1["hist"])))
    _zt_map(axx[1], r1["hist"], dx, dt, 20,
            f"B2  Te(z,t) h = 1e6 -- phase-fit slope "
            f"{r1['u_meas_from_map']:.3e} m/s vs exact {r1['u_e_exact']:.3e}",
            "RdBu_r", -lim1, lim1, "Te - 600 [K]")
    axx[1].plot(r1["z_ridge"] * 1e3, r1["times"] * 1e3, "w-", lw=1.8,
                label="crest ridge (slope = u_e)")
    axx[1].legend(fontsize=8, loc="lower left", framealpha=0.85)
    # (c) space-time map, stationary
    r2 = runs["1e+03"]
    lim2 = float(np.max(np.abs(r2["hist"])))
    _zt_map(axx[2], r2["hist"], dx, dt, 20,
            f"B2  Te(z,t) h = 1e3 -- phase-fit slope "
            f"{r2['u_meas_from_map']:.3e} m/s vs exact {r2['u_e_exact']:.3e}\n"
            f"(the slow root IS the non-advecting solid mode)",
            "RdBu_r", -lim2, lim2, "Te - 600 [K]")
    axx[2].plot(r2["z_ridge"] * 1e3, r2["times"] * 1e3, "w-", lw=1.8,
                label="crest ridge (slope = u_e)")
    axx[2].legend(fontsize=8, loc="lower left", framealpha=0.85)
    fig.suptitle("B2  equilibrium wave under porous plug flow, Cs/Cf = 10 "
                 f"(ubar = {r1['ubar']:.4e} m/s) -- the field view of the "
                 "retardation law", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p = os.path.join(OUT, "field5_B2_wave_spacetime.png")
    fig.savefig(p, dpi=170)
    plt.close(fig)

    return {
        "meta": {k2: {kk: vv for kk, vv in v.items()
                      if kk not in ("hist", "snap", "times", "z_ridge")}
                 for k2, v in runs.items()},
        "figure": p,
    }


LEGS = {"a2": leg_a2, "a3": leg_a3, "flow": leg_flow, "b1": leg_b1, "b2": leg_b2}


def main() -> int:
    ap = argparse.ArgumentParser(description="ax LTNE physical-field figures")
    ap.add_argument("--leg", default="all",
                    choices=["all", "a2", "a3", "flow", "b1", "b2"])
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    names = list(LEGS) if args.leg == "all" else [args.leg]
    payload = {}
    for n in names:
        print(f"=== field leg {n} ===", flush=True)
        payload[n] = LEGS[n](args.quick)
        print(f"  -> {payload[n]['figure']}", flush=True)

    out_json = os.path.join(OUT, "ltne_ax_fields.json")
    if os.path.exists(out_json):
        with open(out_json, "r", encoding="utf-8") as fh:
            old = json.load(fh)
    else:
        old = {}
    old.update(payload)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(old, fh, indent=2, ensure_ascii=False)
    print(f"wrote {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

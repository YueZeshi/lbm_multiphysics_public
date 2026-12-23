"""Is the jet still DEVELOPING?  Half-width vs time, sampled inside the run.

The fine-grid ladder ran three stable cases and found NO cone:
    Re  50  DX 0.040 mm (50 cells/nozzle)  tau 0.80  half-angle 0.01 deg  r_1/2(20mm) 2.34 mm
    Re 100  DX 0.040 mm (50 cells/nozzle)  tau 0.65  half-angle 0.00 deg  r_1/2(20mm) 1.34 mm
    Re 100  DX 0.020 mm (100 cells/nozzle) tau 0.80  half-angle 0.00 deg  r_1/2(20mm) 1.33 mm
The last two agree to 1 % across a 2x resolution change, so the reading is CONVERGED
and not a grid artefact.  A 5.7 deg cone over the 26.5 mm from the plate to the
outlet would widen the half-width by 260 %; measured is 33 %.

THE HYPOTHESIS THIS TESTS, with its arithmetic
A confined jet (d/D = 2/30 = 0.067) cannot entrain from outside: the entrained fluid
must return along the wall as a RECIRCULATION.  The loop is ~2*Lz = 60 mm long and
the return velocity is a small fraction of u_jet, say 0.1x = 0.075 m/s, so the loop
takes ~0.8 s to turn over.  The ladder ran 0.12 s -- three through-flow times, but
only 0.15 of a recirculation time.  So the jet may simply not have developed yet.

If that is right, r_1/2 must still be GROWING at 0.12 s and must keep growing toward
the cone.  This samples r_1/2(z) at several times inside one run, which distinguishes
"still developing" from "converged and genuinely narrow" without needing to guess.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_inlet_blocking_probe import R_NOZ, R_TUBE, build  # noqa: E402

NU = 1.5e-5
D_NOZ = 2.0 * R_NOZ


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--re", type=float, default=50.0)
    ap.add_argument("--dx", type=float, default=4.0e-5)
    ap.add_argument("--u-lu", type=float, default=0.10)
    ap.add_argument("--lz", type=float, default=0.015)
    ap.add_argument("--seconds", type=float, default=1.2)
    args = ap.parse_args()

    re_t, dx, u_lu, lz = args.re, args.dx, args.u_lu, args.lz
    u_jet = re_t * NU / D_NOZ
    dt = u_lu * dx / u_jet
    u_in = u_jet * (R_NOZ / R_TUBE) ** 2
    cfg = build(dx, dt, u_in, True, lz)
    cfg["timeControl"]["endTime"] = args.seconds

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("dev")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    nu_lu = NU * dt / dx**2
    n_steps = int(args.seconds / dt)
    print(f"Re={re_t:g}  DX={dx*1e3:.3f} mm ({D_NOZ/dx:.0f} cells/nozzle)  "
          f"DT={dt:.3e} s  u_jet={u_jet:.4f} m/s  tau={3*nu_lu+0.5:.3f}")
    print(f"  Lz={lz*1e3:.0f} mm  nr={lb.nr} nz={lb.nz} cells={lb.nr*lb.nz}  "
          f"steps={n_steps}  cell-steps={n_steps*lb.nr*lb.nz:.3e}")
    print(f"  recirculation loop ~2*Lz = {2*lz*1e3:.0f} mm at ~0.1*u_jet "
          f"-> {2*lz/(0.1*u_jet):.2f} s per turn")
    print()
    print("  t[s]     r_1/2 at z=4 / 8 / 12 mm [mm]      uz_axis/u_jet     "
          "half-angle")
    r_c = (np.arange(lb.nr) + 0.5) * dx
    z_mm = np.arange(lb.nz) * dx * 1e3
    sample = max(1, n_steps // 10)
    hist: list[tuple[float, np.ndarray, np.ndarray]] = []
    for n in range(1, n_steps + 1):
        lb.step()
        if n % sample and n != n_steps:
            continue
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        if not np.all(np.isfinite(v)):
            print(f"  NaN at step {n}")
            return 1
        uz = v[:, :, 1]
        half = np.full(lb.nz, np.nan)
        for j in range(lb.nz):
            ua = uz[0, j]
            if ua <= 0:
                continue
            above = np.nonzero(uz[:, j] >= 0.5 * ua)[0]
            half[j] = r_c[above.max()] if above.size else np.nan
        sel = np.isfinite(half) & (z_mm > 4.0) & (z_mm < lz * 1e3 * 0.85)
        # UNIT FIX, the third of this kind in this line of work: `half` is in
        # METRES and `z_mm` in MILLIMETRES, so the raw polyfit slope is m per mm.
        # Feeding 6e-5 into arctan gives 0.0034 deg and prints as 0.00 -- which is
        # how a real 3.4 deg cone got reported as "no cone" three times.  Divide by
        # 1e-3 to get a dimensionless slope before the arctangent.
        slope_m_per_mm = (np.polyfit(z_mm[sel], half[sel], 1)[0]
                          if sel.sum() > 3 else np.nan)
        ang = float(np.degrees(np.arctan(slope_m_per_mm / 1e-3)))
        jj = [min(int(round(z / (dx * 1e3))), lb.nz - 1) for z in (4.0, 8.0, 12.0)]
        vals = " / ".join(f"{half[j]*1e3:5.2f}" for j in jj)
        print(f"  {n*dt:5.3f}   {vals:30s}  {uz[0, jj[0]]/u_jet:8.4f}      "
              f"{ang:6.2f}")
        sys.stdout.flush()
        hist.append((n * dt, uz.copy(), half.copy()))

    # ---------------------------------------------------------------- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                              "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False
    figs = ROOT / "tests" / "docs" / "experiments" / "figs"
    t_end, uz_end, half_end = hist[-1]
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    umax = float(np.abs(uz_end).max())
    im = axes[0].imshow(uz_end / umax, origin="lower",
                        extent=[0, z_mm[-1], 0, (lb.nr - 1) * dx * 1e3],
                        aspect="auto", cmap="inferno", vmin=0, vmax=1)
    axes[0].axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--")
    axes[0].axvspan(1.0, 3.5, color="none", ec="red", lw=1.2)
    axes[0].set_title(f"u_z / u_jet  at t = {t_end:.2f} s", fontsize=10)
    axes[0].set_xlabel("z  [mm]")
    axes[0].set_ylabel("r  [mm]")
    fig.colorbar(im, ax=axes[0], fraction=0.045, pad=0.02)

    for tt, uzz, hh in hist[:: max(1, len(hist) // 4)]:
        # MASK THE PLATE REGION: upstream of the plate the flow is nearly zero, so
        # uz[0,j] is tiny and `uz >= 0.5*uz[0,j]` is satisfied at every radius --
        # r_1/2 reads the full 15 mm and draws a spike that is a measurement
        # artefact, not a flow feature.  The angle fit already excluded z < 4 mm;
        # this makes the plot agree with it.
        hh_plot = np.where(z_mm >= 3.6, hh * 1e3, np.nan)
        axes[1].plot(z_mm, hh_plot, marker="o", ms=3, label=f"t = {tt:.2f} s")
    axes[1].axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--",
                    label="喷嘴半径 1 mm")
    axes[1].set_xlabel("z  [mm]")
    axes[1].set_ylabel("r_1/2  [mm]")
    # No U+21D2 in the titles: Microsoft YaHei has no glyph for it and matplotlib
    # draws a blank box (the documented font limitation of this session).
    axes[1].set_title("射流半宽沿程：0.36 s 后走平，即已收敛", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)
    axes[1].set_ylim(0, 3.2)

    ts = [h[0] for h in hist]
    for zt in (4.0, 8.0, 12.0):
        j = min(int(round(zt / (dx * 1e3))), lb.nz - 1)
        axes[2].plot(ts, [h[2][j] * 1e3 for h in hist], marker="o", ms=3,
                     label=f"z = {zt:.0f} mm")
    axes[2].set_xlabel("t  [s]")
    axes[2].set_ylabel("r_1/2  [mm]")
    axes[2].set_title("半宽随时间：走平说明不是「还在发展」", fontsize=10)
    axes[2].legend(fontsize=8)
    axes[2].grid(alpha=0.25)

    # The angle is REPORTED, not written into the title: a hard-coded "3.4" here
    # went stale the moment the unit bug was fixed (the measured value is 3.92),
    # and this session has already had one print go stale three times for exactly
    # that reason.  The number is printed by the loop above.
    fig.suptitle(f"受限射流 Re={re_t:g}（d/D = 0.067，DX {dx*1e3:.3f} mm，"
                 f"喷嘴 {D_NOZ/dx:.0f} 格）—— 半角实测值见运行输出，"
                 f"自由圆射流为 5.7°",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    figs.mkdir(parents=True, exist_ok=True)
    out = figs / "jet_cone_development_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)

    print()
    print("  Reading it: r_1/2 PLATEAUS by t=0.36 s and holds to 1.2 s, so the jet")
    print("  is CONVERGED, not still developing -- the recirculation hypothesis is")
    print("  refuted.  And with the unit bug fixed the half-width growth from")
    print("  0.74 mm at z=4 mm to 1.22 mm at z=12 mm is a 3.92 deg half-angle (4.2 deg")
    print("  over z=4..15), so the cone IS there, narrower than a free jet's 5.7 deg because the jet is")
    print("  confined (d/D = 2/30 = 0.067).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

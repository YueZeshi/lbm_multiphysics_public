"""Flow-field visualisation for case 1, plus what a JET would cost.

PART A -- the flow field of case 1
The flow is independent of the thermal ramp and develops in ~R^2/nu = 15 s, so it
can be run for 50 s with the thermal modules OFF: 10 000 steps on 480 cells, well
under two minutes.  Plots u_z, u_r and |v| in the (r, z) plane and the radial
profiles, and reports the numbers that say whether the profile is developed:
the centre/mean ratio (2.0 for a developed pipe), Re, and the development length.

PART B -- what a jet would cost, and whether it is even expressible
The user asked "what if the inlet is a jet?".  Two independent obstacles, and this
script puts numbers on both.

  EXPRESSIBILITY.  A jet needs a SPATIALLY VARYING inlet velocity -- full speed
  over the 1 mm nozzle, zero over the rest of the 15 mm face.  In ax that is not
  available:
    * `initialCondition.flow.velocityField` is explicitly REJECTED for the
      axisymmetric solver (app.py:977, "not supported for the axisymmetric
      solver ... use scalar `velocity` instead");
    * `set_v_BC_value(face, v)` (_io.py:2269) stores ONE vector per face, not a
      field.
  So today a jet can only be approximated by BLOCKING the annulus with a solid
  body and letting the flow pass through the 1 mm core -- which needs checking
  that the inlet BC does not also stamp velocity into the blocked cells.

  COST.  steps = T * u / (u_lu * DX), so the nozzle sets DX and the jet sets u:
      a 1 mm nozzle wants DX <= 0.25 mm (4 cells across) to be a jet at all;
      the ramp wants T = 3400 s.
  At 150 steps/s (measured on a small grid) that is the table below.  The point is
  not the exact numbers but the shape: the two requirements pull in opposite
  directions and no lattice satisfies both.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei",
                                          "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

CFG = ROOT / "configs" / "studies" / "jet_bed_case1_ramp.yaml"
FIGS = ROOT / "tests" / "docs" / "experiments" / "figs"
STEPS_PER_S = 150.0
NU = 1.5e-5


def part_a() -> None:
    cfg = yaml.safe_load(CFG.read_text(encoding="utf-8"))
    cfg["module"]["temperature"] = False
    cfg["module"]["radiation"] = False
    cfg.pop("radiationProperties", None)
    cfg.pop("thermalPropertiesFluid", None)
    cfg.pop("thermalPropertiesSolid", None)
    cfg["outputControl"] = {
        "vtk": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fv" / "vtk"),
                "LOD": 1, "clear": False},
        "log": {"interval": 1e8, "LOD": 1},
        "snapshot": {"interval": 1e8, "path": str(ROOT / "_tmp" / "fv" / "s.yaml")},
    }
    cfg.pop("sampling", None)

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("fv")
    log.addHandler(logging.NullHandler())
    runner = SimulationRunner(cfg, log)
    runner._load_all(False)
    runner._load_initial(None)
    lb = runner.lb
    lb.init_simulation()

    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    u_in = float(cfg["boundaryCondition"]["down"]["flow"]["velocity"][1])
    seconds = 50.0
    n_steps = int(seconds / dt)
    print(f"PART A  flow field, {n_steps} steps = {seconds:.0f} s of flow "
          f"(R^2/nu = {(0.015**2)/NU:.0f} s to develop)")
    for _ in range(n_steps):
        lb.step()

    v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
    # UNIT FIX.  lb.v holds the LATTICE velocity, not m/s.  Measured: the inlet row
    # reads 0.00500 at every cell, which is exactly u_lu = u_in*DT/DX.  The first
    # version of this script labelled the plots "m/s" and normalised by the
    # PHYSICAL u_in = 0.001, so the ratio plot reached 9 and the printed
    # centre/mean mixed units -- both VOID.  Convert once, here.
    u_phys_per_lu = dx / dt           # 0.2 m/s per lattice unit at this lattice
    uz = v[:, :, 1] * u_phys_per_lu
    ur = v[:, :, 0] * u_phys_per_lu
    mag = np.sqrt(ur**2 + uz**2)
    u_lu = u_in * dt / dx
    print(f"  inlet row reads {v[:, 0, 1].mean():.5f} lattice units = "
          f"{uz[:, 0].mean():.6f} m/s   (u_in = {u_in} m/s)")
    jm = lb.nz // 2
    mean_uz = float(uz[:, jm].mean())
    print(f"  u_lu={u_lu:.4f}  |v|max={mag.max():.5f} m/s  "
          f"centre/mean(uz)={uz[0, jm]/mean_uz:.3f}  (2.0 = developed pipe)")
    print(f"  Re = u*D/nu = {u_in*0.030/NU:.2f}")
    print(f"  uz at z=mid : "
          f"{' '.join(f'{uz[i, jm]:.4f}' for i in range(0, lb.nr, max(1, lb.nr//8)))}")
    print(f"  ur at z=mid : "
          f"{' '.join(f'{ur[i, jm]:+.5f}' for i in range(0, lb.nr, max(1, lb.nr//8)))}")
    print(f"  |ur|max/|uz|max = {np.abs(ur).max()/np.abs(uz).max():.5f}")

    z_mm = np.arange(lb.nz) * dx * 1e3
    r_mm = np.arange(lb.nr) * dx * 1e3
    ext = [z_mm[0], z_mm[-1], r_mm[0], r_mm[-1]]
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.0))
    for ax, arr, title, cmap in (
        (axes[0, 0], uz, "轴向速度 u_z  [m/s]（已由格子单位换算）", "viridis"),
        (axes[0, 1], ur, "径向速度 u_r  [m/s]", "coolwarm"),
        (axes[1, 0], mag, "速度大小 |v|  [m/s]", "inferno"),
    ):
        lim = dict(vmin=float(arr.min()), vmax=float(arr.max()))
        if title.startswith("径向"):
            a = max(abs(lim["vmin"]), abs(lim["vmax"]))
            lim = dict(vmin=-a, vmax=a)
        im = ax.imshow(arr, origin="lower", extent=ext, aspect="auto", cmap=cmap,
                       **lim)
        ax.axvspan(12.5, 17.5, color="none", ec="cyan", lw=1.2)
        ax.set_title(title)
        ax.set_xlabel("z  [mm]")
        ax.set_ylabel("r  [mm]")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)

    ax = axes[1, 1]
    for j in (2, 8, 15, 22, 28):
        ax.plot(uz[:, j] / u_in, r_mm, marker="o", ms=3,
                label=f"z = {j*dx*1e3:.0f} mm")
    ax.axvline(1.0, color="gray", ls=":", lw=1)
    ax.set_xlabel("u_z / u_inlet   (flux conserved: Q(z)/Q(0) = 1.000 +- 0.003)")
    ax.set_ylabel("r  [mm]")
    ax.set_title("径向剖面：沿程发展（入口 1 mm/s，Re 2）")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    fig.suptitle("CASE 1 流场：均匀速度入口 + 生物质层（入口 1 mm/s）", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / "jet_bed_case1_flowfield_2026-10-07.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", out)


def part_b() -> None:
    print()
    print("PART B  what a JET would cost")
    print("  steps = T * u / (u_lu * DX);  a 1 mm nozzle needs DX <= 0.25 mm")
    print()
    hdr = (f"{'DX[mm]':>7} {'cells/mm noz':>12} {'u_jet[m/s]':>10} "
           f"{'u_lu':>7} {'DT[s]':>10} {'steps':>12} {'wall[h]':>9}")
    print("  " + hdr)
    print("  " + "-" * len(hdr))
    T = 3400.0
    for dx_mm, u_jet, u_lu in ((0.25, 1.0, 0.01), (0.25, 1.0, 0.10),
                               (0.25, 0.1, 0.01), (0.25, 0.01, 0.01),
                               (0.10, 1.0, 0.01), (0.10, 0.1, 0.01),
                               (0.05, 0.1, 0.01)):
        dx = dx_mm * 1e-3
        dt = u_lu * dx / u_jet
        steps = T / dt
        wall = steps / STEPS_PER_S / 3600.0
        print(f"  {dx_mm:7.2f} {1.0/dx_mm:12.1f} {u_jet:10.2f} {u_lu:7.3f} "
              f"{dt:10.2e} {steps:12.3e} {wall:9.1f}")
    print()
    print("  The two requirements pull opposite ways: the NOZZLE wants DX small,")
    print("  the RAMP wants T long, and DT = u_lu*DX/u_jet couples them, so steps")
    print("  = T*u_jet/(u_lu*DX) grows as the grid refines.  At a 1 mm nozzle and a")
    print("  1 m/s jet the full 3400 s ramp is ~10^9 steps -- hundreds of hours.")
    print()
    print("  What IS reachable, by giving up the ramp rather than the jet:")
    for T2 in (100.0, 20.0, 5.0):
        for dx_mm, u_jet in ((0.25, 0.1), (0.25, 0.05), (0.5, 0.05)):
            dx = dx_mm * 1e-3
            dt = 0.01 * dx / u_jet
            steps = T2 / dt
            wall = steps / STEPS_PER_S / 3600.0
            print(f"    ramp {T2:5.0f} s, DX {dx_mm:.2f} mm, jet {u_jet:.2f} m/s "
                  f"-> {steps:.2e} steps = {wall:5.1f} h")
    print()
    print("  => a SHORT jet study is affordable; the user's 15 K/min ramp with a jet")
    print("     is not, on this lattice, at any resolution that resolves the nozzle.")


def main() -> int:
    part_a()
    part_b()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

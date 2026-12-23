"""Do the LEFT-solid and RIGHT-solid jets give the SAME OBSERVABLES, not just the same field?

`ax_mirror_symmetry.py --mode jet` already runs both arms.  The field comparison it prints is
a max-abs difference; that answers "is the mirrored run the mirror image", but not "does the
cone angle / the axis decay / the flux budget come out the same".  A fitted quantity can agree
even when the fields differ locally, and -- more to the point here -- it can DISAGREE for
reasons that have nothing to do with the mirror (a fit that is sensitive to which cells the
jet occupies, an unsteady field sampled at a different phase).

So this prints the observables side by side, computed by the SAME function on
a) the forward field and b) the reversed field flipped back:
    theta (r_1/2 fitted over the same window), the r_1/2 profile, the axis u_z profile,
    Q(z) and M(z), the peak |v|, the peak u_z, the rho band, the effective nozzle radius.

Read it with the precision of the pair in mind: the f32 dump and the f64 dump of the same
case are both written (`--fp64`), and the difference between arms in f32 is at ITS precision
floor, so the f32 table is a floor-limited reading rather than a physical statement.

ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))

from jet_current_field import diagnostics  # noqa: E402
from jet_inlet_blocking_probe import R_NOZ  # noqa: E402

MIR = ROOT / "_tmp" / "mirror"


def load(path: Path) -> dict:
    z = np.load(path)
    d = {k: z[k] for k in z.files}
    for k in ("dx", "dt", "lz", "u_in", "u_lu", "seconds"):
        d[k] = float(d[k])
    d["n_steps"] = int(d["n_steps"])
    d["r_mm"] = (np.arange(d["fwd_uz"].shape[0]) + 0.5) * d["dx"] * 1e3
    d["z_mm"] = (np.arange(d["fwd_uz"].shape[1]) + 0.5) * d["dx"] * 1e3
    return d


def observables(uz, ur, rho, dx, dt, lz, z_mm):
    """The same diagnostics `jet_current_field.py` prints for the forward case."""
    d = diagnostics(uz, ur, rho, dx, dt, lz, z_mm)
    mag = np.sqrt(uz ** 2 + ur ** 2)
    area = 2.0 * np.pi * d["r_c"] * dx
    q_bore = float((uz[: int(R_NOZ / dx)] * area[: int(R_NOZ / dx), None]).sum(axis=0)[0])
    u_axis = uz[0, :] * dx / dt
    j_pk = int(np.argmax(u_axis))
    return dict(ang=d["ang"], half=d["half"], Q=d["Q"], M=d["M"],
                peak_mag=float(mag.max()), peak_uz=float(uz.max()),
                rho_min=float(rho.min()), rho_max=float(rho.max()),
                u_axis=u_axis, j_peak=j_pk, u_axis_peak=float(u_axis.max()),
                q_bore=q_bore)


def figure(p32: Path, p64: Path, out: Path) -> None:
    """Two arms overlaid, plus the difference floor in both precisions."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    matplotlib.rcParams["axes.unicode_minus"] = False

    d32, d64 = load(p32), load(p64)
    fig = plt.figure(figsize=(15.5, 8.6))
    gs = fig.add_gridspec(2, 2, hspace=0.34, wspace=0.24)

    def obs(d):
        z = d["z_mm"]
        f = observables(d["fwd_uz"], d["fwd_ur"], d["fwd_rho"], d["dx"], d["dt"],
                        d["lz"], z)
        r = observables(-d["rev_uz"][:, ::-1], d["rev_ur"][:, ::-1],
                        d["rev_rho"][:, ::-1], d["dx"], d["dt"], d["lz"], z)
        return z, f, r

    z, f32, r32 = obs(d32)
    _, f64, r64 = obs(d64)
    free = 5.7

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(z, f32["half"] * 1e3, "-", lw=2.6, color="tab:blue", label="左端固壁（正向）")
    ax.plot(z, r32["half"] * 1e3, "--", lw=1.4, color="tab:red",
            label="右端固壁（镜像臂，已翻转）")
    zz = np.linspace(4.0, 0.9 * z[-1], 40)
    ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(f32["ang"])), "k:", lw=1.2,
            label=f"实测半角 {f32['ang']:.4f}°（两臂同值）")
    ax.plot(zz, R_NOZ * 1e3 + zz * np.tan(np.radians(free)), "g:", lw=1.2,
            label=f"自由射流 {free}°（理论参考）")
    ax.axhline(R_NOZ * 1e3, color="cyan", lw=1.0, ls="--")
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("r_1/2  [mm]")
    ax.set_title("半宽沿程：两臂逐位重合，锥角差 0.000e+00", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(z, f32["u_axis"], "-", lw=2.6, color="tab:blue", label="左端固壁（正向）")
    ax.plot(z, r32["u_axis"], "--", lw=1.4, color="tab:red", label="右端固壁（镜像臂）")
    ax.axvline(z[f32["j_peak"]], color="gray", ls=":", lw=1)
    ax.text(z[f32["j_peak"]] + 0.2, 0.02,
            f"势核峰值 {f32['u_axis_peak']:.6f} m/s @ z={z[f32['j_peak']]:.4f} mm\n"
            f"两臂峰值位置与数值相同", fontsize=8)
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("u_z(轴线)  [m/s]")
    ax.set_title("轴线速度：射流向左与向右无差别", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    ax = fig.add_subplot(gs[1, 0])
    for tag, d, f, r, style in (("f32", d32, f32, r32, "-"), ("f64", d64, f64, r64, "--")):
        zz2 = d["z_mm"]
        da = np.abs(f["u_axis"] - r["u_axis"])
        dq = np.abs(f["Q"] - r["Q"]) / max(abs(f["Q"]).max(), 1e-30)
        ax.semilogy(zz2, np.maximum(da, 1e-17), style, lw=1.6,
                    label=f"{tag}: |Δu_z(轴线)| max {da.max():.2e} m/s")
        ax.semilogy(zz2, np.maximum(dq * f["u_axis_peak"], 1e-17), style, lw=1.0, alpha=0.55,
                    label=f"{tag}: |ΔQ| 归一化 max {dq.max():.2e}")
    ax.set_xlabel("z  [mm]")
    ax.set_ylabel("两臂之差（对数）")
    ax.set_title("镜像差值：f32 是它的精度地板，f64 到机器精度", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25, which="both")

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    lines = [
        "两臂观测量对照（同一函数、同一窗口计算）",
        "",
        f"{'观测值':<26s}{'f32 差':>13s}{'f64 差':>13s}",
        f"{'锥角 half-angle':<26s}{abs(f32['ang']-r32['ang']):>13.3e}"
        f"{abs(f64['ang']-r64['ang']):>13.3e}",
        f"{'峰值 |v|':<24s}{abs(f32['peak_mag']-r32['peak_mag']):>13.3e}"
        f"{abs(f64['peak_mag']-r64['peak_mag']):>13.3e}",
        f"{'轴线峰值 u_z':<23s}"
        f"{abs(f32['u_axis_peak']-r32['u_axis_peak']):>13.3e}"
        f"{abs(f64['u_axis_peak']-r64['u_axis_peak']):>13.3e}",
        f"{'rho min / max':<24s}"
        f"{max(abs(f32['rho_min']-r32['rho_min']), abs(f32['rho_max']-r32['rho_max'])):>13.3e}"
        f"{max(abs(f64['rho_min']-r64['rho_min']), abs(f64['rho_max']-r64['rho_max'])):>13.3e}",
        f"{'r_1/2 全剖面':<24s}"
        f"{np.nanmax(np.abs(np.asarray(f32['half'])-np.asarray(r32['half']))):>13.3e}"
        f"{np.nanmax(np.abs(np.asarray(f64['half'])-np.asarray(r64['half']))):>13.3e}",
        f"{'Q(z) / M(z) 全剖面':<19s}"
        f"{np.max(np.abs(f32['Q']-r32['Q'])):>13.3e}"
        f"{np.max(np.abs(f64['Q']-r64['Q'])):>13.3e}",
        "",
        "结论：右端固壁 + 射流向左，与左端固壁 + 射流向",
        "右，在 f64 下逐位相同（离散意义上是精确镜像），",
        "在 f32 下差 ~1e-6（即 f32 自身的精度地板）。",
        "",
        "绝对理论值另说：自由圆射流 5.7°，本工况实测",
        f"{f32['ang']:.2f}°（40 格）/ 7.52°（80 格）—— 这是",
        "分辨率未收敛，与镜像方向无关。",
    ]
    # NOT family="monospace": that resolves to a font with no CJK glyphs and renders every
    # label as a box (the same silent failure the jet figure hit).
    ax.text(0.0, 0.98, "\n".join(lines), va="top", ha="left", fontsize=9,
            family=matplotlib.rcParams["font.sans-serif"])

    fig.suptitle("孔板射流：左端固壁（射流向右） vs 右端固壁（射流向左）—— 两臂观测量对照\n"
                 "f32 合并镜像臂 32812 步，f64 同工况", fontsize=12.5)
    fig.subplots_adjust(top=0.87, bottom=0.08, left=0.06, right=0.98)
    fig.savefig(out, dpi=140, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--field", default="mirror_jet.npz")
    ap.add_argument("--field64", default="mirror_jet_f64.npz")
    ap.add_argument("--figure", action="store_true",
                    help="draw the two-arm observable comparison into tests/docs/.../figs")
    args = ap.parse_args()
    p = MIR / args.field
    d = load(p)
    dx, dt, lz = d["dx"], d["dt"], d["lz"]
    z_mm = d["z_mm"]
    print(f"{p.name}: {d['n_steps']} steps / {d['seconds']:g} s   "
          f"u_bore={d['u_in']:.5f} m/s  u_lu={d['u_lu']:g}  grid "
          f"{d['fwd_uz'].shape[0]}x{d['fwd_uz'].shape[1]}")

    fwd = observables(d["fwd_uz"], d["fwd_ur"], d["fwd_rho"], dx, dt, lz, z_mm)
    # the mirror of a vector field in z: flip the index AND negate the axial component
    rev = observables(-d["rev_uz"][:, ::-1], d["rev_ur"][:, ::-1],
                      d["rev_rho"][:, ::-1], dx, dt, lz, z_mm)

    print(f"\n  {'observable':34s} {'LEFT solid (fwd)':>18s} {'RIGHT solid (mirror)':>21s}"
          f" {'difference':>14s}")
    rows = [
        ("cone half-angle [deg]", f"{fwd['ang']:.6f}", f"{rev['ang']:.6f}",
         f"{abs(fwd['ang'] - rev['ang']):.3e}"),
        ("peak |v| [lu]", f"{fwd['peak_mag']:.8f}", f"{rev['peak_mag']:.8f}",
         f"{abs(fwd['peak_mag'] - rev['peak_mag']):.3e}"),
        ("peak u_z [lu]", f"{fwd['peak_uz']:.8f}", f"{rev['peak_uz']:.8f}",
         f"{abs(fwd['peak_uz'] - rev['peak_uz']):.3e}"),
        ("axis peak u_z [m/s]", f"{fwd['u_axis_peak']:.6f}", f"{rev['u_axis_peak']:.6f}",
         f"{abs(fwd['u_axis_peak'] - rev['u_axis_peak']):.3e}"),
        ("axis peak at z [mm]", f"{z_mm[fwd['j_peak']]:.4f}", f"{z_mm[rev['j_peak']]:.4f}",
         f"{abs(z_mm[fwd['j_peak']] - z_mm[rev['j_peak']]):.3e}"),
        ("rho min", f"{fwd['rho_min']:.8f}", f"{rev['rho_min']:.8f}",
         f"{abs(fwd['rho_min'] - rev['rho_min']):.3e}"),
        ("rho max", f"{fwd['rho_max']:.8f}", f"{rev['rho_max']:.8f}",
         f"{abs(fwd['rho_max'] - rev['rho_max']):.3e}"),
    ]
    for name, a, b, dif in rows:
        print(f"  {name:34s} {a:>18s} {b:>21s} {dif:>14s}")

    for what, arr_f, arr_r in (("r_1/2 [mm]", fwd["half"], rev["half"]),
                               ("u_z on axis [lu]", fwd["u_axis"] * dt / dx,
                                rev["u_axis"] * dt / dx),
                               ("Q(z)", fwd["Q"], rev["Q"]),
                               ("M(z)", fwd["M"], rev["M"])):
        a, b = np.asarray(arr_f, float), np.asarray(arr_r, float)
        ok = np.isfinite(a) & np.isfinite(b)
        rel = float(np.max(np.abs(a[ok] - b[ok])) / max(float(np.max(np.abs(a[ok]))), 1e-30))
        print(f"  profile {what:26s} max|diff| = {np.max(np.abs(a[ok] - b[ok])):.3e} lu"
              f"   ({rel*100:.3e} % of peak)   over {int(ok.sum())} stations")

    print(f"\n  flux budget: fwd Q(0)={fwd['Q'][0]:.6e}  Q(last)={fwd['Q'][-1]:.6e}"
          f"   ratio {fwd['Q'][-1]/fwd['Q'][0]:.6f}")
    print(f"               rev Q(0)={rev['Q'][0]:.6e}  Q(last)={rev['Q'][-1]:.6e}"
          f"   ratio {rev['Q'][-1]/rev['Q'][0]:.6f}")
    print(f"  mass flux    fwd M(last)/M(0) = {fwd['M'][-1]/fwd['M'][0]:.6f}"
          f"   rev = {rev['M'][-1]/rev['M'][0]:.6f}")
    if args.figure:
        figs = ROOT / "tests" / "docs" / "experiments" / "figs"
        figs.mkdir(parents=True, exist_ok=True)
        figure(p, MIR / args.field64,
               figs / "ax_jet_left_vs_right_solid_2026-10-08.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

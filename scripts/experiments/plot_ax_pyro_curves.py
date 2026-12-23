"""plot_ax_pyro_curves.py -- TGA curves of an axisymmetric (LBM_ax) pyrolysis run.

Reads the runner's ``sampling:`` CSVs of one leg and draws the four readouts the
pyrolysis literature actually compares on:

  (a) species inventory  m_i(t)/m0   -- moisture / wood / intermediate / char
      (solid) and tar / syngas (volatile), on one axis;
  (b) mass closure  sum_i m_i/m0     -- the stoichiometry + inventory check;
  (c) solid-phase temperature at the particle centre, 2 mm below the centre and
      6 mm below it, plus the FURNACE programme line (the ramp the BC stamps);
  (d) centreline profiles of the final frame: T_solid(r) and the volatile
      concentration, read straight off the last checkpoint if one is given.

Normalisation: ``m0 = wood + moisture`` at t = 0 (the sample's initial dry+wet
mass), i.e. the TGA convention.  ``Y_solid`` = (wood + intermediate + char)/m0.

Usage
-----
    python scripts/experiments/plot_ax_pyro_curves.py \
        --sampling sampling_ax_pyro_ramp60 \
        [--config configs/ax_pyro_tga_ramp60.yaml] \
        [--ckpt ckpt_ax_pyro_ramp60] [--out-dir _tmp/ax_pyro_viz]

Outputs
-------
<out-dir>/curves.png  and  <out-dir>/curve_table.txt  (ASCII only: the Windows
console is GBK and a U+2212 in a print literal dies after the run is over).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

SOLID = ("moisture", "wood", "intermediate", "char")
VOLATILE = ("tar", "syngas")
COLOURS = {"moisture": "C0", "wood": "C2", "intermediate": "C1", "char": "k",
           "tar": "C3", "syngas": "C4", "N2": "0.7"}


# ── io ────────────────────────────────────────────────────────────────────
def read_series(path: Path) -> tuple[np.ndarray, np.ndarray, str]:
    """Runner CSV -> (t, values, column name); skips the '#' metadata header."""
    t, y = [], []
    name = ""
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 2:
                continue
            try:
                a, b = float(parts[0]), float(parts[1])
            except ValueError:
                name = parts[1]
                continue
            t.append(a)
            y.append(b)
    return np.asarray(t), np.asarray(y), name


class Leg:
    def __init__(self, sampling_dir: Path):
        self.dir = sampling_dir
        self.integrals: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self.points: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for p in sorted(sampling_dir.glob("*.csv")):
            t, y, name = read_series(p)
            if t.size == 0:
                continue
            if p.stem.endswith("_global_integral"):
                # runner names the file <field>_S_global_integral.csv
                key = p.stem[: -len("_global_integral")]
                self.integrals[key[:-2] if key.endswith("_S") else key] = (t, y)
            elif p.stem.endswith("_point"):
                self.points[p.stem[: -len("_point")]] = (t, y)

    def inv(self, sp: str) -> tuple[np.ndarray, np.ndarray]:
        return self.integrals[sp]

    def norm(self, sp: str, t_ref: np.ndarray, m0: float) -> np.ndarray:
        """Species mass on ``t_ref``, normalised by m0; zeros if not sampled."""
        if sp not in self.integrals:
            return np.zeros_like(t_ref)
        ts, vs = self.integrals[sp]
        return on_grid(t_ref, ts, vs) / m0


def on_grid(t_ref: np.ndarray, t_src: np.ndarray, v_src: np.ndarray) -> np.ndarray:
    return np.interp(t_ref, t_src, v_src, left=v_src[0], right=v_src[-1])


def last_frame_profiles(ckpt_dir: Path, cfg) -> tuple | None:
    """Radial / axial solid-temperature cuts from the newest checkpoint."""
    import re
    if not ckpt_dir or not cfg:
        return None
    paths = sorted(ckpt_dir.glob("step_*.npz"),
                   key=lambda p: int(re.search(r"step_(\d+)", p.name).group(1)))
    if not paths:
        return None
    with np.load(paths[-1], allow_pickle=True) as d:
        f = {k: d[k] for k in d.files}
    dx = float(cfg["spaceControl"]["DX"])
    lo, hi = cfg["thermalPropertiesSolid"]["normalize"]["Trange"]
    Ts = lo + (hi - lo) * f["TS_S"]
    solid = f["solid"] > 0
    nr, nz = Ts.shape
    r_mm = (np.arange(nr) + 0.5) * dx * 1e3
    z_mm = (np.arange(nz) + 0.5) * dx * 1e3
    # Cut plane = the FIRST geometry zone's axial centre, so the panel follows
    # the particle instead of a hard-coded 12 mm (which is right for the TGA
    # pellet and wrong for the 150 mm thick particle).
    j_mid = None
    for _name, spec in (cfg.get("geometry") or {}).items():
        c = spec.get("center") if isinstance(spec.get("center"), list) else None
        if c and len(c) >= 2:
            j_mid = int(round(float(c[1]) / dx)) - 1
            break
    if j_mid is None:
        j_mid = nz // 2
    j_mid = min(max(j_mid, 0), nz - 1)
    Ts_r = np.where(solid[:, j_mid], Ts[:, j_mid], np.nan)
    Ts_z = np.where(solid[0, :], Ts[0, :], np.nan)      # nearest the axis
    Ts_part = Ts_r
    return r_mm, z_mm, Ts_r, Ts_z, Ts_part


# ── figures ───────────────────────────────────────────────────────────────
def draw_curves(leg: Leg, furnace, out: Path, dpi: int,
                ckpt_dir: Path | None = None, cfg=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tw, w_raw = leg.inv("wood")
    moist = leg.integrals.get("moisture")
    m0 = w_raw[0] + (moist[1][0] if moist else 0.0)

    fig, axes = plt.subplots(2, 2, figsize=(12.6, 8.2))

    # (a) species inventory -------------------------------------------------
    ax = axes[0][0]
    t = tw
    axr_a = ax.twinx()
    for sp in SOLID:
        if sp not in leg.integrals:
            continue
        style = ":" if sp == "moisture" else "-"
        ax.plot(t, leg.norm(sp, t, m0), style, lw=2,
                color=COLOURS.get(sp), label=sp)
    peak_gas = 0.0
    for sp in VOLATILE:
        if sp not in leg.integrals:
            continue
        y = leg.norm(sp, t, m0)
        peak_gas = max(peak_gas, float(y.max()))
        axr_a.plot(t, y, "--", lw=1.8, color=COLOURS.get(sp),
                   label=f"{sp} (gas, right axis)")
    axr_a.set_ylim(0, max(peak_gas * 1.25, 1e-12))
    axr_a.set_ylabel("volatile mass / m0", fontsize=8)
    axr_a.tick_params(labelsize=7)
    ax.set_ylabel("solid mass / m0")
    ax.set_title("(a) species inventory (m0 = wood + moisture at t=0)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr_a.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, ncol=2, loc="upper left")

    # (b) closure + cumulative ---------------------------------------------
    ax = axes[0][1]
    total = np.zeros_like(t)
    solid_sum = np.zeros_like(t)
    for sp, (ts, vs) in leg.integrals.items():
        if sp == "N2":
            continue
        y = on_grid(t, ts, vs) / m0
        total += y
        if sp in SOLID:
            solid_sum += y
    ax.plot(t, total, "-", lw=2, color="k", label="sum of all pyro species / m0")
    ax.plot(t, solid_sum, "-", lw=2, color="C2", label="Y_solid = (wood+inter+char)/m0")
    gas = np.zeros_like(t)
    for sp in VOLATILE:
        if sp in leg.integrals:
            gas += leg.norm(sp, t, m0)
    ax.plot(t, gas, "-", lw=1.8, color="C3", label="(tar + syngas)/m0")
    ax.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax.set_ylabel("normalised mass")
    ax.set_title("(b) inventory closure and solid conversion")
    ax.legend(fontsize=8)

    # (c) temperatures ------------------------------------------------------
    ax = axes[1][0]
    for key, style in (("TS_center", "-"), ("TS_surface", "--"),
                       ("TF_center", ":"), ("TF_r6mm", "-.")):
        if key not in leg.points:
            continue
        ts, vs = leg.points[key]
        ax.plot(ts, vs, style, lw=2 if key.startswith("TS") else 1.5,
                color="C1" if key.startswith("TS") else "C0", label=key)
    if furnace is not None:
        tf, tv = furnace
        ax.plot(tf, tv, color="0.45", lw=1.6, label="furnace programme")
    ax.set_ylabel("temperature (K)")
    ax.set_title("(c) temperature probes (solid TS solid / gas TF dashed)")
    ax.legend(fontsize=8)

    # (d) final-frame profiles off the last checkpoint ----------------------
    ax = axes[1][1]
    prof = last_frame_profiles(ckpt_dir, cfg) if ckpt_dir else None
    if prof is not None:
        r_mm, z_mm, Ts_r, Ts_z, Ts_part = prof
        # TS lives only in the solid; in gas cells it keeps its initial 300 K.
        # Both cuts are therefore masked to the pellet, otherwise the profile is
        # 770 K spikes separated by 300 K plateaus and reads as an instability.
        ax.plot(r_mm, Ts_r, "-o", ms=3, lw=1.8, color="C1",
                label="radial cut at the particle-centre column")
        ax.plot(z_mm, Ts_z, "-s", ms=3, lw=1.8, color="C0",
                label="axial cut on the axis")
        ax.set_xlabel("r (mm)  [radial cut]      z (mm)  [axial cut]")
        ax.set_ylabel("T_solid (K)", color="k")
        # A nearly-isothermal particle spans ~0.03 K; matplotlib would then park
        # everything into an offset notation and the panel would read as noise.
        ax.ticklabel_format(axis="y", useOffset=False, style="plain")
        ax.margins(y=0.2)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
        span = float(np.nanmax(Ts_r) - np.nanmin(Ts_r)) if np.isfinite(Ts_r).any() else float("nan")
        ax.set_title(f"(d) final-frame T_solid profiles (pellet only); "
                     f"radial span = {span:.3f} K", fontsize=9)
    else:
        ax.axis("off")
        ax.set_title("(d) final readout")
        gas_sum = leg.norm("tar", t, m0) + leg.norm("syngas", t, m0)
        txt = (f"final time        : {t[-1]:.1f} s\n"
               f"Y_solid          : {solid_sum[-1]:.4f}\n"
               f"(tar+syngas)/m0  : {gas_sum[-1]:.4f}\n"
               f"sum / m0         : {total[-1]:.5f}\n"
               f"wood / m0        : {leg.norm('wood', t, m0)[-1]:.4f}\n"
               f"char / m0        : {leg.norm('char', t, m0)[-1]:.4f}\n")
        for key in ("TS_center", "TS_r6mm", "TF_center"):
            if key in leg.points:
                txt += f"{key:<16s}: {leg.points[key][1][-1]:.2f} K\n"
        ax.text(0.02, 0.95, txt, va="top", family="monospace", fontsize=9,
                transform=ax.transAxes,
                bbox=dict(boxstyle="round", fc="#f5f5f5", ec="0.7"))

    for row in axes:
        for a in row[:1]:
            if a is not ax:
                a.set_xlabel("t (s)")
                a.grid(alpha=0.3)
    fig.suptitle(f"ax (LBM_ax) pyrolysis TGA curves   |   {leg.dir.name}", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out, dpi=dpi)
    plt.close(fig)


# ── text table ────────────────────────────────────────────────────────────
def write_table(leg: Leg, out: Path) -> None:
    tw, w_raw = leg.inv("wood")
    moist = leg.integrals.get("moisture")
    m0 = w_raw[0] + (moist[1][0] if moist else 0.0)
    t = tw
    rows = []
    idx = np.unique(np.linspace(0, len(t) - 1, 13).round().astype(int))
    hdr = (f"{'t[s]':>7s} {'wood':>9s} {'inter':>9s} {'char':>9s} "
           f"{'tar':>9s} {'syngas':>9s} {'Y_sol':>8s} {'sum':>9s} "
           f"{'TS_c':>8s} {'TS_6mm':>8s} {'TF_c':>8s}")
    rows.append(hdr)
    rows.append("-" * len(hdr))
    for i in idx:
        vals = {sp: leg.norm(sp, t, m0)[i] for sp in SOLID + VOLATILE
                if sp in leg.integrals}
        total_i = sum(vals.values())
        ysolid = vals.get("wood", 0) + vals.get("intermediate", 0) + vals.get("char", 0)
        pts = {k: on_grid(t, *leg.points[k])[i]
               for k in ("TS_center", "TS_r6mm", "TF_center") if k in leg.points}
        rows.append(
            f"{t[i]:7.1f} {vals.get('wood', 0):9.5f} {vals.get('intermediate', 0):9.5f} "
            f"{vals.get('char', 0):9.5f} {vals.get('tar', 0):9.5f} "
            f"{vals.get('syngas', 0):9.5f} {ysolid:8.4f} {total_i:9.5f} "
            f"{pts.get('TS_center', float('nan')):8.2f} "
            f"{pts.get('TS_r6mm', float('nan')):8.2f} "
            f"{pts.get('TF_center', float('nan')):8.2f}")
    rows.append("")
    rows.append(f"m0 (wood + moisture at t=0) = {m0:.6e} kg")
    out.write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


def furnace_programme(cfg, tmax: float) -> tuple[np.ndarray, np.ndarray] | None:
    if not cfg:
        return None
    rad = cfg.get("radiationProperties", {})
    if rad.get("type") != "ramp":
        return None
    start, rate = float(rad["start"]), float(rad["rate"])
    unit = rad.get("unit", "K/s")
    kps = rate / 60.0 if str(unit).startswith("K/min") else rate
    t = np.linspace(0.0, tmax, 400)
    return t, start + kps * t


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sampling", required=True, type=Path)
    ap.add_argument("--config", type=Path, default=None)
    ap.add_argument("--ckpt", type=Path, default=None)
    ap.add_argument("--out-dir", required=True, type=Path)
    ap.add_argument("--dpi", type=int, default=150)
    args = ap.parse_args()

    import matplotlib  # noqa: F401
    matplotlib.use("Agg")

    leg = Leg(args.sampling)
    if "wood" not in leg.integrals:
        raise SystemExit(f"no wood_S_global_integral.csv in {args.sampling}")
    tmax = leg.inv("wood")[0][-1]

    cfg = None
    if args.config and args.config.exists():
        from ruamel.yaml import YAML
        cfg = YAML(typ="safe").load(args.config.read_text(encoding="utf-8"))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    png = args.out_dir / "curves.png"
    draw_curves(leg, furnace_programme(cfg, tmax), png, args.dpi,
                ckpt_dir=args.ckpt, cfg=cfg)
    print(f"wrote {png}")
    write_table(leg, args.out_dir / "curve_table.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

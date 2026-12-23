"""Role: Plot the exchange-coefficient x viscosity sweep on the T736 leg.

Callers: manual (``python scripts/experiments/plot_ax_T736_transfer_visc_sweep.py``
after ``create_ax_T736_transfer_visc_sweep.py`` + the legs have run).

Panels
------
(0,0) centre solid temperature transients, colour = h (mu held at the base value)
(0,1) centre solid temperature transients, colour = mu (h held at the base value)
(1,0) peak centre solid temperature vs h (twin axis: time of the peak)
(1,1) peak centre solid temperature vs mu (twin axis: time of the peak)
(2,0) solid-gas centre temperature gap (TS - TF) transients, colour = h
(2,1) solid-gas centre temperature gap transients, colour = mu
(3,0) cumulative escaped syngas vs time, colour = h
(3,1) cumulative escaped syngas vs time, colour = mu

Diverged legs are drawn up to their last finite sample and marked with an x (same
convention as the darcy sweep plots: a leg that NaN'd is *shown*, not silently
dropped).  Every cell, including the (h = 2, mu = 1) base, is read from this sweep's
own run dirs -- the archived ``ax_T736_park3_v1`` leg predates the solid-thermal
refactor and must not be mixed in.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUN_ROOT = ROOT / "runs/benchmarks/park3_ax/transfer_visc_sweep"
OUT_DIR = RUN_ROOT / "visualizations"

BASE_AS = 1.3376e-06
BASE_TS = 170.0
END_TIME_S = 800.0

H_LEVELS = (0.2, 2.0, 20.0)
MU_SCALES = (0.25, 0.5, 1.0, 2.0, 4.0)


def mu_si(scale: float, t_k: float = 736.0) -> float:
    """Sutherland viscosity at 736 K for a scaled As (mu is linear in As)."""
    return BASE_AS * scale * t_k**1.5 / (t_k + BASE_TS)


def read_col(path: Path, key: str, floor: float = 0.5) -> list[tuple[float, float]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(line for line in f if not line.startswith("#"))]
    out = []
    for r in rows:
        try:
            t = float(r["t (s)"])
            v = float(r[key])
        except (KeyError, ValueError):
            continue
        if np.isfinite(t) and np.isfinite(v) and v > floor:
            out.append((t, v))
    return out


def leg_dirs() -> dict[tuple[float, float], Path]:
    """Map (h, mu_scale) -> sampling dir.

    Every cell, including the (h=2, mu=1) base, is read from the sweep's own run dirs.
    Do NOT fall back to ``runs/benchmarks/park3_ax/ax_T736_park3_v1``: that leg predates
    the 22:16 solid-thermal refactor (solidCp/solidCond -> per-species
    thermal), so mixing it in silently compares two property sets.
    """
    legs: dict[tuple[float, float], Path] = {}
    for d in sorted(RUN_ROOT.glob("*/sampling")):
        tag = d.parent.name
        if not tag.startswith("h") or "_mu" not in tag:
            continue
        h_s, mu_s = tag[1:].split("_mu")
        legs[(float(h_s.replace("p", ".")), float(mu_s.replace("p", ".")))] = d
    return legs


def series_points(pts: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    if not pts:
        return np.empty(0), np.empty(0)
    arr = np.asarray(pts, dtype=float)
    return arr[:, 0], arr[:, 1]


def main() -> int:
    legs = leg_dirs()
    data = {}
    for key, d in legs.items():
        ts = read_col(d / "TS_center_point.csv", "TS_center (K)")
        if not ts:
            continue
        tf = read_col(d / "TF_center_point.csv", "TF_center (K)")
        w = read_col(d / "wood_S_global_integral.csv", "wood_S", 0.0)
        i = read_col(d / "intermediate_S_global_integral.csv", "intermediate_S", -1.0e300)
        c = read_col(d / "char_S_global_integral.csv", "char_S", 0.0)
        conv = []
        if w:
            m0 = w[0][1] + i[0][1] + c[0][1]
            conv = [(t, 100.0 * (1.0 - (wv + iv + cv) / m0)) for (t, wv), (_, iv), (_, cv) in zip(w, i, c)]
        gap = [(t, ts_v - tf_v) for (t, ts_v), (_, tf_v) in zip(ts, tf)] if len(tf) == len(ts) else []
        sg = read_col(d / "syngas_outlet_outlet_flux.csv", "syngas_outlet_cumulative (kg)", -1.0e300)
        peak_t, peak_v = max(ts, key=lambda kv: kv[1])
        data[key] = dict(
            ts=ts,
            gap=gap,
            conv=conv,
            syngas=sg,
            t_end=ts[-1][0],
            peak=peak_v,
            t_peak=peak_t,
            completed=ts[-1][0] >= END_TIME_S - 1.0,
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    colors = {0.2: "#1f77b4", 2.0: "#2ca02c", 20.0: "#d62728"}
    mu_colors = {0.25: "#9467bd", 0.5: "#17becf", 1.0: "#2ca02c", 2.0: "#ff7f0e", 4.0: "#8c564b"}
    fig, axes = plt.subplots(4, 2, figsize=(13.8, 15.8))

    def transient(ax, spec, colfn, ylabel, field):
        for (h, mu) in spec:
            d = data.get((h, mu))
            if d is None:
                continue
            xs, ys = series_points(d[field])
            if xs.size == 0:
                continue
            color = colfn(mu) if spec is mu_spec else colfn(h)
            ax.plot(xs, ys, color=color, lw=1.8 if d["completed"] else 1.2,
                    alpha=0.95 if d["completed"] else 0.7, label=f"h={h:g}, mu x{mu:g}")
            if not d["completed"]:
                ax.plot(xs[-1], ys[-1], "x", color=color, ms=7)
        ax.set_xlabel("t (s)")
        ax.set_ylabel(ylabel)

    h_spec = [(h, 1.0) for h in H_LEVELS]
    mu_spec = [(2.0, mu) for mu in MU_SCALES]

    transient(axes[0, 0], h_spec, lambda h: colors[h], "solid centre temperature (K)", "ts")
    transient(axes[0, 1], mu_spec, lambda mu: mu_colors[mu], "solid centre temperature (K)", "ts")

    def peak_panel(ax, spec, xfn, xlabel):
        xs, ys, tpk, div = [], [], [], []
        for h, mu in spec:
            d = data.get((h, mu))
            if d is None:
                continue
            if not d["completed"]:
                div.append(xfn(h, mu))
                continue
            xs.append(xfn(h, mu))
            ys.append(d["peak"])
            tpk.append(d["t_peak"])
        order = np.argsort(xs)
        xs = np.asarray(xs)[order]
        ys = np.asarray(ys)[order]
        tpk = np.asarray(tpk)[order]
        ax.plot(xs, ys, "o-", color="#1f77b4", lw=1.8)
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.0f} K", (x, y), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8.5)
        if div:
            ax.text(0.02, 0.03, "diverged before first sample: " + ", ".join(f"{v:g}" for v in div),
                    transform=ax.transAxes, fontsize=8, color="#d62728")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("peak centre solid temperature (K)")
        ax2 = ax.twinx()
        ax2.plot(xs, tpk, "s--", color="#d62728", lw=1.4, label="time of peak")
        ax2.set_ylabel("time of peak (s)")
        ax2.legend(loc="upper right", fontsize=8.5)

    peak_panel(axes[1, 0], h_spec, lambda h, mu: h, "exchange coefficient h [W/m2K]")
    peak_panel(axes[1, 1], mu_spec, lambda h, mu: mu, "viscosity scale (x base)")

    transient(axes[2, 0], h_spec, lambda h: colors[h], "T_solid - T_gas at the centre (K)", "gap")
    transient(axes[2, 1], mu_spec, lambda mu: mu_colors[mu], "T_solid - T_gas at the centre (K)", "gap")

    def gas_panel(ax, spec, colfn, xlabel_="t (s)"):
        for h, mu in spec:
            d = data.get((h, mu))
            if d is None:
                continue
            xs, ys = series_points(d["syngas"])
            if xs.size == 0:
                continue
            lab = f"h={h:g}, mu x{mu:g}"
            ax.plot(xs, ys, color=colfn(h if spec is h_spec else mu), lw=1.8 if d["completed"] else 1.2,
                    alpha=0.95 if d["completed"] else 0.7, label=lab)
        ax.set_xlabel(xlabel_)
        ax.set_ylabel("cumulative syngas out (kg)")

    gas_panel(axes[3, 0], h_spec, lambda h: colors[h])
    gas_panel(axes[3, 1], mu_spec, lambda mu: mu_colors[mu])

    for col in (0, 1):
        ax = axes[0, col]
        ax.axhline(736.0, color="0.55", ls=":", lw=1.0, label="736 K")
        ax.legend(fontsize=7.5, ncol=1, loc="upper left")
    for col in (0, 1):
        axes[2, col].legend(fontsize=7.5, ncol=1, loc="upper left")
    axes[0, 0].set_title("exchange coefficient sweep (viscosity at base)")
    axes[0, 1].set_title("viscosity sweep (exchange coefficient at base h=2)")
    axes[1, 0].set_title("peak centre temperature vs h")
    axes[1, 1].set_title("peak centre temperature vs mu")
    axes[2, 0].set_title("coupling gap vs h")
    axes[2, 1].set_title("coupling gap vs mu")
    for ax in (axes[3, 0], axes[3, 1]):
        ax.legend(fontsize=7.5)

    fig.suptitle(
        "T736 devolatilization: exchange coefficient and gas viscosity impact on the solid centre temperature",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.985))
    png = OUT_DIR / "transfer_visc_sweep.png"
    fig.savefig(png, dpi=170)
    fig.savefig(png.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {png}")

    with (OUT_DIR / "transfer_visc_sweep_metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["h_W_m2K", "mu_scale", "mu_736K_Pa_s", "completed", "t_last_s", "peak_TS_centre_K",
                    "t_peak_s", "gap_at_peak_K", "final_conversion_pct", "syngas_end_kg"])
        for (h, mu), d in sorted(data.items()):
            conv_end = d["conv"][-1][1] if d["conv"] else float("nan")
            gap_peak = d["gap"][-1][1] if d["gap"] else float("nan")
            for t, g in d["gap"]:
                if abs(t - d["t_peak"]) < 2.6:
                    gap_peak = g
                    break
            sg_end = d["syngas"][-1][1] if d["syngas"] else float("nan")
            w.writerow([f"{h:g}", f"{mu:g}", f"{mu_si(mu):.4e}", int(d["completed"]), f"{d['t_end']:.1f}",
                        f"{d['peak']:.2f}" if d["completed"] else "",
                        f"{d['t_peak']:.0f}" if d["completed"] else "",
                        f"{gap_peak:.2f}" if d["completed"] else "",
                        f"{conv_end:.2f}" if d["completed"] else "",
                        f"{sg_end:.4e}" if d["completed"] else ""])
    print(f"wrote {OUT_DIR / 'transfer_visc_sweep_metrics.csv'}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

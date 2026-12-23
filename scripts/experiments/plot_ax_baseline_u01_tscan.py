"""Plot the frozen six-temperature baseline family.

Two rows x six temperatures: top = solid mass fraction ``m/m0`` (sum of the
wood + intermediate + char global integrals over its t=0 value), bottom =
centre temperature (solid, with the gas centre as a thin dash-dot).  Each panel
overlays Park's Fig. 3 digitisation and the upstream OpenFOAM v2606 run, both
from ``data/reference/park_macro_tga_of_v2606``.

The family under ``benchmarks/park3_ax/baseline_u01_`` is the frozen
reference for later iterations: OF's dynamic viscosity (``basis: dynamic``),
Sc = 1 species diffusion, the P1-equivalent surface emissivity 0.2366, the
physical gas capacity book (``capacityDensity: physical`` +
``fluidCapacityVolumetric``), DT = 2.5e-3, and the inherited ``derived`` solid /
fluid diffusivity arms (the Prandtl arm is ~100x slower per step, see
````).

Legs still running are drawn as thin dashed lines and their title is marked
``(running)``; the panel reads whatever rows exist, so this is safe to run
mid-family.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
REF = ROOT / "data" / "reference" / "park_macro_tga_of_v2606"
FIG = ROOT / "tests" / "docs" / "experiments" / "figs"
DAT = ROOT / "tests" / "docs" / "experiments" / "data"
LOGS = RUNS / "baseline_u01_2026-10-24"

LEVELS = (633, 688, 736, 783, 831, 879)
END = {633: 1500, 688: 1200, 736: 800, 783: 800, 831: 600, 879: 500}
FIELDS = ("wood", "intermediate", "char")


def read_table(path: Path) -> tuple[list[str], list[list[str]]]:
    if not path.exists():
        return [], []
    with path.open(encoding="utf-8", errors="replace") as fh:
        rows = [ln for ln in fh if not ln.startswith("#")]
    rd = csv.reader(rows)
    hdr = [h.strip() for h in next(rd, [])]
    return hdr, [r for r in rd if r]


def column(path: Path, name: str, skip_nan: bool = True) -> list[tuple[float, float]]:
    hdr, rows = read_table(path)
    if name not in hdr:
        return []
    idx = hdr.index(name)
    out: list[tuple[float, float]] = []
    for r in rows:
        if len(r) <= idx:
            continue
        try:
            t, v = float(r[0]), float(r[idx])
        except ValueError:
            continue
        if skip_nan and v != v:  # NaN
            continue
        out.append((t, v))
    return out


def l_iter(d: Path, field: str) -> dict[float, float]:
    return {t: v for t, v in column(d / f"{field}_S_global_integral.csv", f"{field}_S", False)}


def mass_curve(d: Path) -> list[tuple[float, float]]:
    per = [l_iter(d, f) for f in FIELDS]
    if not all(per):
        return []
    init = sum(next(iter(p.values())) for p in per)
    if init == 0.0:
        return []
    ts = sorted(set().union(*[set(p) for p in per]))
    return [(t, sum(p.get(t, 0.0) for p in per) / init) for t in ts]


def te(rows: list[tuple[float, float]], target: float) -> float | None:
    prev = None
    for t, v in rows:
        if prev is not None and prev[1] > target >= v:
            t0, v0 = prev
            return t if v0 == v else t0 + (v0 - target) * (t - t0) / (v0 - v)
        prev = (t, v)
    return None


def done(path: Path) -> bool:
    return path.exists() and "DONE in" in path.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    fig, axes = plt.subplots(
        2,
        len(LEVELS),
        figsize=(3.4 * len(LEVELS), 7.6),
        gridspec_kw={"height_ratios": [1.0, 1.0]},
        constrained_layout=True,
    )
    table: list[str] = []
    for c, lv in enumerate(LEVELS):
        d = RUNS / f"sampling_ax_T{lv}_baseline_u01"
        mass = mass_curve(d)
        tsc = column(d / "TS_center_point.csv", "TS_center (K)")
        tfc = column(d / "TF_center_point.csv", "TF_center (K)")
        exp_m = column(REF / f"exp_level{lv}.csv", "m_over_m0")
        exp_t = column(REF / f"exp_level{lv}.csv", "T_center_K")
        of_m = column(REF / f"of_ax_level{lv}.csv", "m_total_m0")
        of_t = column(REF / f"of_ax_level{lv}.csv", "T_solid_center_K")
        fin = done(LOGS / f"T{lv}.log")
        lw_main = 1.7 if fin else 1.1
        ls_main = "-" if fin else "--"

        ax = axes[0, c]
        if mass:
            ax.plot(
                *zip(*mass),
                color="tab:blue",
                lw=lw_main,
                ls=ls_main,
                label="LBM" + ("" if fin else " (running)"),
            )
        if of_m:
            ax.plot(*zip(*of_m), color="tab:red", lw=1.3, ls="--", label="OpenFOAM v2606")
        if exp_m:
            ax.plot(*zip(*exp_m), "k.-", ms=4, lw=1.1, label="Park exp")
        ax.axhline(0.5, color="0.7", lw=0.7, ls=":")
        ax.set_title(f"{lv} K", fontsize=10)
        ax.set_xlabel("t [s]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, END[lv] + 20)
        ax.set_ylim(0, 1.05)
        if c == 0:
            ax.set_ylabel("m / m$_0$", fontsize=9)
            ax.legend(fontsize=6.5, loc="lower left")

        ax = axes[1, c]
        if tsc:
            ax.plot(
                *zip(*tsc),
                color="tab:blue",
                lw=lw_main,
                ls=ls_main,
                label="LBM T$_s$ centre",
            )
        if tfc:
            ax.plot(*zip(*tfc), color="tab:cyan", lw=1.0, ls="-.", label="LBM T$_f$ centre")
        if of_t:
            ax.plot(*zip(*of_t), color="tab:red", lw=1.3, ls="--", label="OpenFOAM T$_s$")
        if exp_t:
            ax.plot(*zip(*exp_t), "k.-", ms=4, lw=1.1, label="Park exp")
        ax.axhline(lv, color="0.45", lw=0.8, ls=":")
        peak = max(tsc, key=lambda r: r[1]) if tsc else None
        t50 = te(mass, 0.5)
        sub = []
        if t50 is not None:
            sub.append(f"te50 {t50:.0f}s")
        if peak is not None:
            sub.append(f"pk {peak[1]:.0f}K@{peak[0]:.0f}s")
        ax.set_title(" | ".join(sub), fontsize=8)
        ax.set_xlabel("t [s]", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25)
        ax.set_xlim(0, END[lv] + 20)
        if c == 0:
            ax.set_ylabel("centre T [K]", fontsize=9)
            ax.legend(fontsize=6.5, loc="lower right")

        table.append(
            f"T{lv}: done={fin} te50={'-' if t50 is None else f'{t50:.1f}'} "
            f"peak={'-' if peak is None else f'{peak[1]:.2f}@{peak[0]:.0f}'} "
            f"t_end={'-' if not mass else f'{mass[-1][0]:.0f}'} "
            f"mm0_end={'-' if not mass else f'{mass[-1][1]:.4f}'} wall={lv}"
        )

    fig.suptitle(
        "ax Park pellet — frozen 2026-10-24 baseline "
        "(OF dynamic nu, Sc = 1, eps = 0.2366, physical + pore-volume gas heat capacity, DT 2.5e-3)",
        fontsize=11,
    )
    if "--write" in sys.argv:
        FIG.mkdir(parents=True, exist_ok=True)
        DAT.mkdir(parents=True, exist_ok=True)
        for ext in ("png", "pdf"):
            out = FIG / f"ax_baseline_u01_tscan_2026-10-24.{ext}"
            fig.savefig(out, dpi=150)
            print(f"wrote {out.relative_to(ROOT)}")
        txt = DAT / "ax_baseline_u01_tscan_2026-10-24.txt"
        txt.write_text("\n".join(table) + "\n", encoding="utf-8", newline="\n")
        print(f"wrote {txt.relative_to(ROOT)}")
    for line in table:
        print(line)
    plt.close(fig)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

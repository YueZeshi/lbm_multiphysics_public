"""Read the six-temperature u=0.01 pyrolysis legs and compare them with the anchors.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_analyze.py
    .venv/Scripts/python.exe scripts/experiments/ax_tscan_u01_analyze.py --write

For every level in `benchmarks/park3_ax/tscan_u01_/` it reads the
sampling tables the run itself wrote (`runs/sampling_axT{level}_u01/`), rebuilds
the anchor quantities with the SAME definitions the reference table uses

    Y_solid(t) = (m_wood + m_intermediate + m_char) / m0 ,  m0 = m_wood(0)
    te_Ys_xxx  = first time Y_solid crosses xxx  (linear interpolation)
    X_end      = 100 * (1 - m_char(t_end)/m0)      [%]

(`data/reference/park_macro_tga/anchors.csv`, same crossing rule as
`scripts/cases/of_macro_tga_anchors.py`), and prints LBM / experiment / OF ratios.

Nothing is assumed about the solver: every number printed is re-derived from the
CSV columns, and the raw m0 / t_end used are printed with it, so any row can be
refuted.  `--write` appends the report table to
`tests/docs/experiments/data/ax_tscan_u01_.txt` (script-generated, R68).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

# R08: the Windows console is GBK; never raise on an unencodable character.
sys.stdout.reconfigure(errors="replace")
LEGDIR = REPO / "benchmarks/park3_ax/tscan_u01_2026-10-22"
ANCHORS = REPO / "data/reference/park_macro_tga/anchors.csv"
OUT = REPO / "tests/docs/experiments/data/ax_tscan_u01_2026-10-22.txt"

LEVELS = (633, 688, 736, 783, 831, 879)
CROSSINGS = ("te_Ys_090", "te_Ys_075", "te_Ys_050", "te_Ys_025")
TRUNCATE: float | None = None  # --truncate SECONDS: compare legs with different endTimes on one clock


def _read_series(path: Path) -> tuple[list[float], list[float]]:
    ts: list[float] = []
    vs: list[float] = []
    with path.open(encoding="utf-8", newline="") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or row[0].startswith("t "):
                continue
            ts.append(float(row[0]))
            vs.append(float(row[1]))
    if len(ts) < 2:
        raise SystemExit(f"{path} has {len(ts)} data rows -- leg not finished?")
    return ts, vs


def _crossing(ts: list[float], ys: list[float], level: float) -> float | None:
    """First t where ys <= level, linearly interpolated between samples."""
    for i in range(1, len(ys)):
        if ys[i] <= level:
            if ys[i - 1] == ys[i]:
                return ts[i]
            f = (ys[i - 1] - level) / (ys[i - 1] - ys[i])
            return ts[i - 1] + f * (ts[i] - ts[i - 1])
    return None


def _anchors() -> dict[tuple[int, str], dict[str, float | None]]:
    table: dict[tuple[int, str], dict[str, float | None]] = {}
    with ANCHORS.open(encoding="utf-8", newline="") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    head = rows[0]
    for row in rows[1:]:
        rec: dict[str, float | None] = {}
        for k, v in zip(head, row, strict=False):
            rec[k] = None if v == "" else (float(v) if k != "source" else v)  # type: ignore[assignment]
        table[(int(rec["level_K"]), str(rec["source"]))] = rec  # type: ignore[arg-type]
    return table


def _leg_metrics(level: int, pattern: str = "runs/sampling_axT{level}_u01") -> dict[str, float | None]:
    d = REPO / pattern.format(level=level)
    t, wood = _read_series(d / "wood_S_global_integral.csv")
    _, inter = _read_series(d / "intermediate_S_global_integral.csv")
    _, char = _read_series(d / "char_S_global_integral.csv")
    if TRUNCATE is not None:
        # compare legs that ran to different endTimes on one clock
        keep = [i for i, ti in enumerate(t) if ti <= TRUNCATE]
        if len(keep) < 2:
            raise SystemExit(f"T{level}: fewer than 2 samples below --truncate {TRUNCATE} s")
        t = [t[i] for i in keep]
        wood = [wood[i] for i in keep]
        inter = [inter[i] for i in keep]
        char = [char[i] for i in keep]
    m0 = wood[0]
    if m0 <= 0:
        raise SystemExit(f"T{level}: m0 = {m0} -- not a solid-charged leg")
    ys = [(w + i + c) / m0 for w, i, c in zip(wood, inter, char)]
    out: dict[str, float | None] = {
        "m0_kg": m0,
        "t_end_s": t[-1],
        "y_solid_end": ys[-1],
        "char_m0_end": char[-1] / m0,
        # TGA conversion = mass-loss fraction = 1 - Y_solid_end.  NOT 1 - char/m0:
        # at low T most of the remaining mass sits in the wood/intermediate pools,
        # so the char-only complement reads ~99 % where the TGA anchor reads ~68 %.
        # Verified against the anchor identity 1 - 0.2110 = 78.9 % at 736 K.
        "X_end_pct": 100.0 * (1.0 - ys[-1]),
    }
    for name in CROSSINGS:
        out[name] = _crossing(t, ys, float(name.rsplit("_", 1)[1]) / 100.0)
    return out


def _peak(path: Path) -> tuple[float, float]:
    t, v = _read_series(path)
    i = max(range(len(v)), key=v.__getitem__)
    return v[i], t[i]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write", action="store_true", help="append the table to the data file")
    ap.add_argument("--pattern", default="runs/sampling_axT{level}_u01",
                    help="sampling dir template (use runs/sampling_axT{level}_ngs_dh_nb_suth "
                         "to read the 0.005 m/s parent family)")
    ap.add_argument("--levels", default=None, help="comma-separated levels, e.g. 736")
    ap.add_argument("--truncate", type=float, default=None,
                    help="read every leg only up to SECONDS (fair A/B across different endTimes)")
    args = ap.parse_args()

    global LEVELS, TRUNCATE
    TRUNCATE = args.truncate
    if args.levels:
        LEVELS = tuple(int(x) for x in args.levels.split(","))
    anchors = _anchors()
    lines: list[str] = []
    lines.append("=== ax 六温度热解腿（当前 736 K 生产参数 + 入口 0.010 m/s） ===")
    lines.append("腿 = benchmarks/park3_ax/tscan_u01_2026-10-22/ax_T{level}_u01.yaml")
    lines.append("判据同 data/reference/park_macro_tga/anchors.csv（Y_solid 线性插值首穿越）")
    lines.append("")
    lines.append(
        f"{'level':>5} {'t_end':>6} {'m0_kg':>10} "
        f"{'te90':>7} {'te75':>7} {'te50':>7} {'te25':>7} "
        f"{'Yend':>7} {'Xend%':>7} {'TSpk':>7} {'TFpk':>7}"
    )

    rows: dict[int, dict[str, float | None]] = {}
    for level in LEVELS:
        cfg = LEGDIR / f"ax_T{level}_u01.yaml"
        if not cfg.exists() and args.pattern.endswith("_u01"):
            print(f"missing config {cfg}", file=sys.stderr)
            continue
        try:
            m = _leg_metrics(level, pattern=args.pattern)
        except SystemExit as exc:
            lines.append(f"{level:>5}  -- {exc}")
            continue
        rows[level] = m
        legdir = REPO / args.pattern.format(level=level)
        tsk, _ = _peak(legdir / "TS_center_point.csv")
        tfk, _ = _peak(legdir / "TF_center_point.csv")
        m["TS_center_peak_K"] = tsk
        m["TF_center_peak_K"] = tfk
        def f(key: str, w: int = 7, p: int = 1) -> str:
            v = m.get(key)
            return f"{v:>{w}.{p}f}" if v is not None else " " * (w - 2) + "--"
        lines.append(
            f"{level:>5} {f('t_end_s', 6, 0)} {f('m0_kg', 10, 6)} "
            f"{f('te_Ys_090')} {f('te_Ys_075')} {f('te_Ys_050')} {f('te_Ys_025')} "
            f"{f('y_solid_end')} {f('X_end_pct')} {f('TS_center_peak_K')} {f('TF_center_peak_K')}"
        )

    lines.append("")
    lines.append("=== 与锚点比（LBM / anchor；te_Ys_050 与 X_end） ===")
    lines.append(f"{'level':>5} {'LBM te50':>9} {'exp':>9} {'ofax':>9} {'of3d':>9} "
                 f"{'LBM/exp':>8} {'LBM/ofax':>9} {'LBM/of3d':>9} {'Xend LBM':>9} {'Xend exp':>9} {'Xend OF':>8}")
    for level in LEVELS:
        m = rows.get(level)
        if m is None:
            continue
        te = m.get("te_Ys_050")
        cells = []
        for src in ("experiment", "ofax", "of3d"):
            a = anchors.get((level, src), {}).get("te_Ys_050")
            cells.append(a)
        xs = anchors.get((level, "experiment"), {}).get("y_solid_end")
        xo = anchors.get((level, "ofax"), {}).get("char_m0_end")
        x_end_exp = 100.0 * (1.0 - xs) if xs is not None else None
        x_end_of = 100.0 * (1.0 - xo) if xo is not None else None
        def g(v: float | None, w: int = 9, p: int = 1) -> str:
            return f"{v:>{w}.{p}f}" if v is not None else " " * (w - 2) + "--"
        ratios = []
        for a in cells:
            ratios.append(f"{te / a:>8.3f}" if (te is not None and a) else " " * 6 + "--")
        lines.append(
            f"{level:>5} {g(te)} {g(cells[0])} {g(cells[1])} {g(cells[2])} "
            f"{ratios[0]} {ratios[1]} {ratios[2]} "
            f"{g(m.get('X_end_pct'))} {g(x_end_exp)} {g(x_end_of, 8)}"
        )

    text = "\n".join(lines) + "\n"
    print(text)
    if args.write:
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {OUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

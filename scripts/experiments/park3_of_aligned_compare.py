"""Park model-3 macro-TGA: LBM vs OpenFOAM, OF-aligned properties, cold start.

Role:
    Run the benchmark config that carries the OpenFOAM property set (Sutherland
    viscosity, Schmidt diffusion, Eucken conductivity, NASA7 cp, per-species
    solid mixture k/cp, Park model-3 mass-based kinetics with the OF activation
    energies) and compare the resulting macro-TGA curve against the OpenFOAM ax
    reference: ``te_Ys_050`` (time to y_solid = 0.50), ``X_end``,
    ``char_frac_end`` and the centre / surface temperature peaks.

Callers:
    ``python scripts/experiments/park3_of_aligned_compare.py run <config>``
    ``python scripts/experiments/park3_of_aligned_compare.py analyze <run_dir>``
    ``python scripts/experiments/park3_of_aligned_compare.py analyze <run_dir>
    --of-json <file.json>``  (compare against an external OF row instead of
    the built-in ``OF_AX_736``)

Why it exists:
    The affine-pressure work moved the chemistry concentrations onto
    the REAL gas density (``_ax_conc_lam``); every leg that declares
    ``flowProperties.gasState`` now runs its Arrhenius rates in kg/m3 instead of
    lattice phi.  This script is the acceptance measurement: it answers "does
    the cold-start OF-aligned 736 K leg now land on the OpenFOAM curve?" with
    the reference definitions from
    ```` §2.

Definitions (same book as ``anchors.csv`` / ``of_macro_tga_anchors.py``):
    m0        = m_wood[0] + m_intermediate[0] + m_char[0]
    y_solid   = (m_wood + m_intermediate + m_char) / m0
                -- OpenFOAM calls the intermediate species "char1"; it IS a
                   solid species and MUST be counted.  Dropping it reads
                   te_Ys_050 = 128.4 s instead of 208.6 s on the 736 K leg
                   (see 
                   §1), i.e. the prose must not claim "intermediate excluded".
    X         = 100 * (1 - y_solid)
    te_Ys_050 = first t with y_solid <= 0.50 (linear interpolation)
    char_frac_end = m_char[-1] / m0

Reference rows:
    The default OF reference is the built-in ``OF_AX_736`` below.  ``--of-json``
    replaces it with a JSON file holding the same metric keys (one object, or a
    list of objects for several OF accounts); a missing / unparsable / incomplete
    file is a loud failure, never a silent fallback to the built-in row.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

OF_AX_736 = {
    "te_Ys_050_s": 221.1,
    "X_end_pct": 78.72,
    "char_frac_end": 0.212768,
    "Tc_peak_K": 958.9,
    "Tc_peak_s": 326.0,
    "Ts_peak_K": 738.8,
    "Ts_peak_s": 326.0,
}

GLOBAL = ("wood", "intermediate", "char")

# metric key -> unit, in print order.  The same keys are the contract of the
# ``--of-json`` reference file (see ``load_of_reference``).
OF_METRIC_UNITS = (
    ("te_Ys_050_s", "s"),
    ("X_end_pct", "%"),
    ("char_frac_end", "-"),
    ("Tc_peak_K", "K"),
    ("Ts_peak_K", "K"),
)


def _read_series(path: Path) -> tuple[np.ndarray, np.ndarray]:
    t, v = [], []
    with path.open(encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or row[0].startswith("t "):
                continue
            try:
                t.append(float(row[0]))
                v.append(float(row[1]))
            except ValueError:
                continue
    return np.asarray(t, dtype=float), np.asarray(v, dtype=float)


# Public alias: the figure script imports the SAME reader, so the published
# figure and the tables of this script can never disagree on how a sampling
# CSV is parsed.
read_series = _read_series


def _interp_cross(t: np.ndarray, y: np.ndarray, level: float) -> float | None:
    """First time the series crosses ``level`` downward (linear interpolation)."""
    idx = np.nonzero(y <= level)[0]
    if idx.size == 0:
        return None
    i = int(idx[0])
    if i == 0:
        return float(t[0])
    y0, y1 = y[i - 1], y[i]
    if y1 == y0:
        return float(t[i])
    frac = (y0 - level) / (y0 - y1)
    return float(t[i - 1] + frac * (t[i] - t[i - 1]))


def _masked_peak(t: np.ndarray, y: np.ndarray, plateau_from: float | None):
    """Peak of ``y`` before ``plateau_from`` (the OF probe tail is frozen)."""
    if plateau_from is None:
        i = int(np.argmax(y))
        return float(y[i]), float(t[i]), None
    keep = t < plateau_from
    if not np.any(keep):
        return None, None, plateau_from
    i = int(np.argmax(y[keep]))
    return float(y[keep][i]), float(t[keep][i]), plateau_from


def analyze(run_dir: Path, label: str = "") -> dict:
    samp = run_dir / "sampling"
    series = {}
    for name in GLOBAL:
        p = samp / f"{name}_S_global_integral.csv"
        if not p.exists():
            raise FileNotFoundError(f"{p} missing -- is sampling armed in the config?")
        series[name] = _read_series(p)

    t = series["wood"][0]
    wood, inter, char = (series[n][1] for n in GLOBAL)
    m0 = float(wood[0] + inter[0] + char[0])
    # OF calls the intermediate species "char1", and the reference book counts
    # it as solid:  y_solid = (m_wood + m_char1 + m_char)/m0.
    y_solid = (wood + inter + char) / m0
    X = 100.0 * (1.0 - y_solid)

    out = {
        "label": label or run_dir.name,
        "n_samples": int(t.size),
        "t_end_s": float(t[-1]),
        "m0_kg": m0,
        "te_Ys_050_s": _interp_cross(t, y_solid, 0.50),
        "te_Ys_075_s": _interp_cross(t, y_solid, 0.75),
        "te_Ys_090_s": _interp_cross(t, y_solid, 0.90),
        "X_end_pct": float(X[-1]),
        "char_frac_end": float(char[-1] / m0),
        "wood_end_frac": float(wood[-1] / m0),
        "inter_end_frac": float(inter[-1] / m0),
    }

    plateau = None
    p = samp / "TS_center_point.csv"
    if p.exists():
        tt, Ts = _read_series(p)
        plateau = _probe_plateau_start(tt, Ts)
        peak, tpk, _ = _masked_peak(tt, Ts, plateau)
        out.update({"Tc_peak_K": peak, "Tc_peak_s": tpk, "probe_plateau_s": plateau,
                    "Ts_end_K": float(Ts[-1])})
    p = samp / "TS_surface_point.csv"
    if p.exists():
        tt, Ts = _read_series(p)
        peak, tpk, _ = _masked_peak(tt, Ts, plateau)
        out.update({"Ts_peak_K": peak, "Ts_peak_s": tpk})
    # fluid temperatures at the same points, useful for the "OF 一套" story
    for key, fname in (("TF_center_K", "TF_center_point.csv"),
                       ("TF_surface_K", "TF_surface_point.csv")):
        p = samp / fname
        if p.exists():
            tt, T = _read_series(p)
            out[key] = float(T[-1])
    return out


def _probe_plateau_start(t: np.ndarray, y: np.ndarray) -> float | None:
    """Start of the frozen probe tail (identical repeated rows), or None."""
    n = y.size
    if n < 10:
        return None
    last = y[-1]
    same = np.isclose(y, last, rtol=0.0, atol=1e-6)
    i = n - 1
    while i > 0 and same[i - 1]:
        i -= 1
    if n - i >= 8:            # a real tail, not a 1-2 sample coincidence
        return float(t[i])
    return None


def load_of_reference(path: Path) -> list[dict]:
    """Load the OF reference row(s) from a JSON file (``--of-json``).

    Contract (R16 -- loud on every problem, never a silent fallback to the
    built-in ``OF_AX_736`` row):

    * the file must exist and be readable UTF-8 JSON;
    * the top level is a JSON object (one OF account) or a list of objects
      (several OF accounts);
    * every row must carry all metric keys of ``OF_METRIC_UNITS`` with numeric
      values; the optional string keys ``label`` / ``source`` are kept as the
      row caption.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise FileNotFoundError(
            f"[park3] --of-json: cannot read OF reference file {path}: {exc}"
        ) from exc
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"[park3] --of-json: OF reference file {path} is not valid JSON: {exc}"
        ) from exc

    rows_in = data if isinstance(data, list) else [data]
    if not rows_in:
        raise ValueError(
            f"[park3] --of-json: OF reference file {path} holds an empty list "
            f"-- there is no OF reference row to compare against"
        )
    legal = ", ".join(key for key, _unit in OF_METRIC_UNITS)
    rows: list[dict] = []
    for i, row in enumerate(rows_in):
        if not isinstance(row, dict):
            raise ValueError(
                f"[park3] --of-json: {path}: row {i} must be a JSON object "
                f"(metric -> value), got {type(row).__name__}"
            )
        missing = [key for key, _unit in OF_METRIC_UNITS if key not in row]
        if missing:
            raise ValueError(
                f"[park3] --of-json: {path}: row {i} is missing metric(s) "
                f"{', '.join(missing)}; legal keys: {legal}"
            )
        clean: dict = {}
        for key, _unit in OF_METRIC_UNITS:
            value = row[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(
                    f"[park3] --of-json: {path}: row {i} metric {key} must be a "
                    f"number, got {value!r}"
                )
            clean[key] = float(value)
        for opt in ("label", "source"):
            if opt in row:
                if not isinstance(row[opt], str):
                    raise ValueError(
                        f"[park3] --of-json: {path}: row {i} optional key {opt} "
                        f"must be a string, got {row[opt]!r}"
                    )
                clean[opt] = row[opt]
        rows.append(clean)
    return rows


def compare(lbm: dict, of: dict | list[dict] | None = None) -> str:
    """LBM-vs-OF reading table.

    ``of`` is the OF reference row (keys of ``OF_METRIC_UNITS``), or a list of
    such rows for several OF accounts.  ``None`` means the built-in
    ``OF_AX_736`` row.
    """
    ref_rows = [OF_AX_736] if of is None else (of if isinstance(of, list) else [of])
    legal = ", ".join(key for key, _unit in OF_METRIC_UNITS)
    blocks = []
    for i, ref_row in enumerate(ref_rows):
        missing = [key for key, _unit in OF_METRIC_UNITS if key not in ref_row]
        if missing:
            raise KeyError(
                f"OF reference row {i} is missing metric(s) "
                f"{', '.join(missing)}; legal keys: {legal}"
            )
        rows = [(key, float(ref_row[key]), unit) for key, unit in OF_METRIC_UNITS]
        lines = [f"{'metric':16s} {'LBM':>12s} {'OF ax':>12s} {'delta':>12s}"]
        if len(ref_rows) > 1:
            caption = ref_row.get("label") or ref_row.get("source") or f"row {i}"
            lines.insert(0, f"OF reference: {caption}")
        for key, ref, unit in rows:
            val = lbm.get(key)
            if val is None:
                lines.append(f"{key:16s} {'-':>12s} {ref:12.4g} {'-':>12s}   ({unit})")
                continue
            delta = float(val) - ref
            pct = (delta / ref * 100.0) if ref else float("nan")
            lines.append(
                f"{key:16s} {float(val):12.4f} {ref:12.4f} "
                f"{delta:+12.4f} ({pct:+.1f} %)"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _run(config: Path, out_dir: Path, end_time: float, sampling_s: float) -> None:
    from LBM.app import run_case
    from LBM.config import load_config

    cfg = load_config(str(config))
    cfg["timeControl"]["endTime"] = float(end_time)
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e12          # no VTK: this is a 1-D curve
    out.setdefault("checkpoint", {})["enabled"] = False
    out.setdefault("log", {})["interval"] = 100
    samp = cfg.setdefault("sampling", {})
    samp["output_dir"] = str(out_dir / "sampling")
    samp["interval"] = float(sampling_s)
    samp["clear"] = True
    print(f"[park3] running {config.name} to t={end_time}s -> {out_dir}", flush=True)
    ok = run_case(cfg, mode="run")
    print(f"[park3] run_case returned {ok}", flush=True)
    if not ok:
        raise SystemExit("production run reported failure")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the OF-aligned leg (production mode)")
    r.add_argument("config")
    r.add_argument("--out-dir", required=True)
    r.add_argument("--end-time", type=float, default=400.0)
    r.add_argument("--sampling", type=float, default=5.0)

    a = sub.add_parser("analyze", help="analyze an existing run directory")
    a.add_argument("run_dir")
    a.add_argument("--label", default="")
    a.add_argument("--of-json", default=None)

    args = ap.parse_args(argv)
    if args.cmd == "run":
        _run(Path(args.config), Path(args.out_dir), args.end_time, args.sampling)
        return 0

    # Load the OF reference BEFORE any analysis work: a broken --of-json file
    # must fail loudly instead of half-doing the job (R16).
    of_rows = load_of_reference(Path(args.of_json)) if args.of_json else None
    res = analyze(Path(args.run_dir), args.label)
    print(json.dumps(res, indent=2, ensure_ascii=False))
    print()
    if of_rows is not None:
        for row in of_rows:
            caption = row.get("label") or row.get("source") or ""
            print(f"[park3] OF reference: {args.of_json}"
                  + (f" ({caption})" if caption else ""))
        print()
    print(compare(res, of_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())

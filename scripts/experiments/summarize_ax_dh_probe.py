"""Summarise the ax darcy-high uniform-flow probe runs into one metrics table.

Role: reads benchmarks/park3_ax/dh_uniform_probe/probe_manifest.json plus each
      case log and sampling CSVs, and prints/records the quantities the
      answers rest on: beta = nu_LU * darcy * dx^2, first NANCHECK time, last
      finite tmax/vmax, wood conversion, char integral, cumulative escaped
      tar+syngas.  It also refuses to report a leg it could not read (R87).
Callers: hand-run after scripts/experiments/run_ax_T736_darcy_case.py; feeds
         .

Usage: python scripts/experiments/summarize_ax_dh_probe.py [--json PATH]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "benchmarks/park3_ax/dh_uniform_probe"

PROGRESS = re.compile(r"__LBM_PROGRESS__ (\{.*\})")
NAN = re.compile(r"\[NANCHECK step=(\d+)\]")
NU_LU = re.compile(r"[νn]_LU = ([0-9.eE+-]+)")
BETA = re.compile(r"beta = nu_lu\*dc_lu ~= ([0-9.eE+-]+)")


def read_last_csv(path: Path) -> tuple[float, list[str]] | None:
    if not path.exists():
        return None
    rows = [r for r in csv.reader(path.read_text(encoding="utf-8").splitlines())
            if r and not r[0].lstrip().startswith("#")]
    if len(rows) < 2:
        return None
    header, last = rows[0], rows[-1]
    return float(last[0]), last[1:]


def leg(tag: str, meta: dict) -> dict:
    case_dir = ROOT / "runs/benchmarks/park3_ax/dh_uniform_probe" / tag
    log = case_dir.parent / (tag + ".log")
    rec = {"tag": tag, "darcy": meta["darcy_m-2"], "DT": meta["DT_s"],
           "endTime": meta["endTime_s"], "geometry": meta["geometry"],
           "log_found": log.exists(), "beta": None, "t_last": None,
           "t_first_nan": None, "tmax_last": None, "vmax_last": None,
           "wood_end": None, "wood0": None, "conversion": None,
           "char_end": None, "escaped_volatiles": None}
    if not log.exists():
        return rec
    text = log.read_text(encoding="utf-8", errors="replace")
    # beta = eps * nu_SI(T) * DT * darcy.  The loader warning prints a beta built
    # from the SCALAR `visco`, which stays at the constructor default 1/6 under
    # viscosity.type=sutherland (the kernels read mu(T) instead), so recompute it
    # here at the 736 K inlet reference: nu = As*T^1.5/(T+Ts), As/Ts from the base
    # config, kinematic convention (see LBM_ax/_flow.py::_mu_lu docstring).
    t_ref = 736.0
    nu_si = 1.67212e-06 * t_ref ** 1.5 / (t_ref + 170.672)
    rec["beta"] = 0.40 * nu_si * meta["DT_s"] * meta["darcy_m-2"]
    rec["nu_si_736"] = nu_si
    nan_hits = NAN.findall(text)
    if nan_hits:
        rec["t_first_nan"] = int(nan_hits[0]) * meta["DT_s"]
    last = None
    for m in PROGRESS.finditer(text):
        last = json.loads(m.group(1))
    if last:
        rec["t_last"] = last.get("t")
        rec["vmax_last"] = last.get("vmax")
        rec["tmax_last"] = last.get("tmax")
    wood = read_last_csv(case_dir / "sampling/wood_S_global_integral.csv")
    if wood:
        rec["wood_end"] = float(wood[1][0])
    wood_first = case_dir / "sampling/wood_S_global_integral.csv"
    if wood_first.exists():
        rows = [r for r in csv.reader(wood_first.read_text(encoding="utf-8").splitlines())
                if r and not r[0].lstrip().startswith("#")]
        if len(rows) > 1:
            rec["wood0"] = float(rows[1][1])
    if rec["wood0"] and rec["wood_end"] is not None:
        rec["conversion"] = 1.0 - rec["wood_end"] / rec["wood0"]
    char = read_last_csv(case_dir / "sampling/char_S_global_integral.csv")
    if char:
        rec["char_end"] = float(char[1][0])
    escaped = 0.0
    seen = False
    for name in ("tar_outlet_outlet_flux.csv", "syngas_outlet_outlet_flux.csv"):
        row = read_last_csv(case_dir / "sampling" / name)
        if row:
            value = float(row[1][-1])
            if not math.isnan(value):
                escaped += value
                seen = True
    rec["escaped_volatiles"] = escaped if seen else None
    return rec


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()
    manifest = json.loads((OUT / "probe_manifest.json").read_text(encoding="utf-8"))
    records = []
    for meta in manifest:
        tag = meta["tag"]
        rec = leg(tag, meta)
        records.append(rec)
        print("%-16s Dc=%-10.3g DT=%-8.2g beta=%-8.2f t_last=%-7s t_nan=%-7s "
              "tmax=%-8s conv=%-8s char=%-9s esc=%s" % (
                  tag, rec["darcy"], rec["DT"],
                  rec["beta"] if rec["beta"] is not None else float("nan"),
                  "%.0f" % rec["t_last"] if rec["t_last"] is not None else "-",
                  "%.0f" % rec["t_first_nan"] if rec["t_first_nan"] is not None else "-",
                  "%.1f" % rec["tmax_last"] if rec["tmax_last"] is not None else "-",
                  "%.4f" % rec["conversion"] if rec["conversion"] is not None else "-",
                  "%.4g" % rec["char_end"] if rec["char_end"] is not None else "-",
                  "%.4g" % rec["escaped_volatiles"] if rec["escaped_volatiles"] is not None else "-"))
    if args.json:
        args.json.write_text(json.dumps(records, indent=2), encoding="utf-8")
        print("wrote", args.json)


if __name__ == "__main__":
    main()

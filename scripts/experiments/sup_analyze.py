"""Summarise one supplementary run: conversion milestones, residue, peak temperatures.

Usage:  python scripts/experiments/sup_analyze.py runs/sup_2026-11-04/<case> [...]
Writes <case>/summary.json and prints one line per case.
"""
import csv
import json
import pathlib
import sys


def read_series(path):
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    head = rows[0]
    data = [(float(r[0]), float(r[1])) for r in rows[1:] if len(r) >= 2]
    return head[1], data


def crossing(series, level):
    """First time the series falls below (or rises above) level, by linear interpolation."""
    for (t0, v0), (t1, v1) in zip(series, series[1:]):
        if (v0 - level) * (v1 - level) <= 0 and v0 != v1:
            return t0 + (level - v0) * (t1 - t0) / (v1 - v0)
    return None


def load(run_dir):
    out = {}
    for name in ("wood", "intermediate", "char", "tar", "syngas"):
        p = run_dir / f"{name}_S_global_integral.csv"
        if p.exists():
            _, out[name] = read_series(p)
    for tag in ("TS_center", "TS_surface", "TF_center", "TF_surface"):
        p = run_dir / f"{tag}_point.csv"
        if p.exists():
            _, out[tag] = read_series(p)
    for name in ("tar", "syngas"):
        p = run_dir / f"{name}_outlet_outlet_flux.csv"
        if p.exists():
            _, out[f"{name}_outlet"] = read_series(p)
    return out


def summarise(run_dir: pathlib.Path) -> dict:
    d = load(run_dir)
    wood = d.get("wood")
    if not wood:
        return {"case": run_dir.name, "error": "no wood series"}

    m0 = wood[0][1]
    wood_v = [v for _, v in wood]
    char_v = [v for _, v in d.get("char", [])] or [0.0] * len(wood)
    inter_v = [v for _, v in d.get("intermediate", [])] or [0.0] * len(wood)
    n = min(len(wood_v), len(char_v), len(inter_v))
    conv = [(wood[i][0], 1.0 - (wood_v[i] + char_v[i] + inter_v[i]) / m0) for i in range(n)]
    res = {
        "case": run_dir.name,
        "m_solid_initial": m0,
        "t_e10": crossing(conv, 0.10),
        "t_e50": crossing(conv, 0.50),
        "t_e90": crossing(conv, 0.90),
        "t_last": conv[-1][0],
        "X_end": conv[-1][1],
        "Wood_end": wood[-1][1] / m0,
    }
    if d.get("char"):
        res["Char_end"] = d["char"][-1][1] / m0
    if d.get("intermediate"):
        res["Intermediate_end"] = d["intermediate"][-1][1] / m0
    if d.get("tar"):
        res["Tar_end"] = d["tar"][-1][1] / m0
    if d.get("syngas"):
        res["Syngas_end"] = d["syngas"][-1][1] / m0
    for tag in ("TS_center", "TS_surface", "TF_center", "TF_surface"):
        if tag in d:
            ts = [v for _, v in d[tag]]
            res[tag + "_max"] = max(ts)
            res[tag + "_end"] = ts[-1]
    return res


def main(argv):
    for arg in argv:
        run_dir = pathlib.Path(arg)
        summary = summarise(run_dir)
        with open(run_dir / "summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        keys = ("t_e10", "t_e50", "t_e90", "X_end", "TS_center_max")
        line = "  ".join(
            f"{k}={summary.get(k):.4g}" if isinstance(summary.get(k), float) else f"{k}={summary.get(k)}"
            for k in keys
        )
        print(f"{summary['case']:<18} {line}")


if __name__ == "__main__":
    main(sys.argv[1:])

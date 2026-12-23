"""Experiment vs OF vs LBM on the three books the user asked about.

The experiment column (`688K/experiment/`) carries what nobody had put on a
common axis: the measured TOTAL mass fraction and BOTH particle temperatures.
OF carries per-species mass and the same probes.  Ours carries the sampling
integrals plus the outlet flux integrals, so the total has to be assembled:

    m_total/m0 = (wood + char1 + char + tar + syngas)_in-domain
                 + (tar + syngas)_exported        <- the flux book
                 all over m0

That export term is the point: a gas species that has left the domain is still
mass the particle lost, and dropping it is what makes a solver look like it
converted too fast.

    .venv/Scripts/python.exe _tmp/exp_vs_of_lbm.py [--out DIR]
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"
LEVEL = 688

LEGS = [
    ("gassrc", "LBM gas-state (6e10)", "#1a7f37"),
    ("derk", "LBM TCalib305 (old)", "#c44e52"),
    ("eq15post", "LBM 2.5e6 (old prod)", "#4c72b0"),
]


def csv_cols(path: pathlib.Path) -> dict[str, np.ndarray]:
    text = path.read_text(encoding="utf-8-sig").splitlines()
    # some Park exports wrap the header line in quotes ("# time_s, ..."), and the
    # header may live inside a comment OR be the first plain row
    stripped = [ln.lstrip('"').rstrip('"') for ln in text]
    header = next((ln.lstrip("#").strip() for ln in stripped
                   if ln.startswith("#") and "," in ln
                   and any(c.isalpha() for c in ln)),
                  None)
    if header is None:
        header = next(ln for ln in stripped if ln and not ln.startswith("#"))
    # the Park exports append the provenance comment INSIDE the header line, so a
    # name can carry "(...)" after the real column name — strip that tail
    names = [h.strip().split("(")[0].strip() for h in header.split(",")]
    body = [ln for ln in stripped if ln.strip() and not ln.startswith("#")]
    a = np.empty((len(body), len(names)))
    for i, ln in enumerate(body):
        v = [x.strip() for x in ln.split(",")]
        for j in range(len(names)):
            a[i, j] = float(v[j]) if j < len(v) and v[j] else np.nan
    return {n: a[:, j] for j, n in enumerate(names)}


def our_series(tag: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    d = ROOT / "_tmp" / f"sampling_matrix_h300T688{tag}"
    out = {}
    for stem in ("wood_S_global_integral", "intermediate_S_global_integral",
                 "char_S_global_integral", "tar_S_global_integral",
                 "syngas_S_global_integral", "tar_outlet_outlet_flux",
                 "syngas_outlet_outlet_flux", "TS_center_point",
                 "TS_surface_point"):
        f = d / f"{stem}.csv"
        if not f.exists():
            continue
        rows = [ln for ln in f.read_text(encoding="utf-8-sig").splitlines()
                if ln.strip() and not ln.startswith("#") and not ln.startswith("t (")]
        parsed = [[float(x) for x in ln.split(",")] for ln in rows]
        a = np.asarray(parsed)
        # the outlet series carry THREE columns: t, instantaneous flux (kg/s),
        # and the sampler's OWN cumulative (kg).  Take the cumulative -- do not
        # integrate the flux again.
        out[stem] = (a[:, 0], a[:, 2] if "outlet" in stem else a[:, 1])
    return out


def our_total(tag: str):
    """(t, m_in_domain/m0, m_exported/m0, m0).

    Two DIFFERENT quantities, and mixing them is the classic error:

    * ``m_in`` -- what is still in the domain.  This is what the experiment's
      ``m_over_m0`` column and OF's ``m_total`` column both report, so it is the
      only apples-to-apples mass comparison.
    * ``m_exported`` -- the sampler's own cumulative through the outlet.  It is
      the FLUX book: gas that has left is mass the particle really lost, and
      ignoring it is what makes a solver look like it converted too slowly.

    Adding the two is a *closure* number (should land near 1), not a yield.
    """
    s = our_series(tag)
    if "wood_S_global_integral" not in s:
        return None
    t = s["wood_S_global_integral"][0]
    m0 = float(s["wood_S_global_integral"][1][0])

    def cum(stem):
        if stem not in s:
            return np.zeros_like(t)
        tt, v = s[stem]
        return np.interp(t, tt, np.nan_to_num(v))

    inv = np.zeros_like(t)
    for stem in ("wood_S_global_integral", "intermediate_S_global_integral",
                 "char_S_global_integral", "tar_S_global_integral",
                 "syngas_S_global_integral"):
        if stem in s:
            inv += np.interp(t, s[stem][0], s[stem][1])
    exp = cum("tar_outlet_outlet_flux") + cum("syngas_outlet_outlet_flux")
    return t, inv / m0, exp / m0, m0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data" / "benchmark" /
                                         "ax_macro_tga_legs" /
                                         "h300_exp_vs_of_2026-10-03"))
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    exp_m = csv_cols(REF / f"{LEVEL}K" / "experiment" /
                     f"massdrop_{LEVEL}K_column.csv")
    exp_T = csv_cols(REF / f"{LEVEL}K" / "experiment" / "temperature_park.csv")
    of = {src: csv_cols(REF / f"{LEVEL}K" / src / "mass_yields.csv")
          for src in ("of3d", "ofax")}
    of_T = {src: csv_cols(REF / f"{LEVEL}K" / src / "temperature_probes_1s.csv")
            for src in ("of3d", "ofax")}

    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))

    # (a) in-domain mass / m0  (the only apples-to-apples mass comparison)
    ax = axes[0, 0]
    ax.plot(exp_m["time_s"], exp_m["m_over_m0"], "o-", lw=2.0, ms=4,
            color="#000000", label="Park experiment", zorder=6)
    for src, c in (("of3d", "#7f7f7f"), ("ofax", "#b0b0b0")):
        d = of[src]
        tot = d["m_wood_kg"] + d["m_char1_kg"] + d["m_char_kg"]
        ax.plot(d["time_s"], tot / d["m_total_kg"][0], lw=1.3, ls="--", color=c,
                label=f"OF/{src}")
    for tag, lab, c in LEGS:
        got = our_total(tag)
        if got is None:
            continue
        t, m_in, m_exp, _ = got
        ax.plot(t, m_in, lw=1.7, color=c, label=lab)
        ax.plot(t, m_in + m_exp, lw=1.0, ls=":", color=c, alpha=0.75)
    ax.plot([], [], ":", color="0.45", label="LBM: in-domain + exported (closure)")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("mass remaining in the particle / m0")
    ax.set_title("(a) the mass book  (dotted = closure check, should sit near 1)",
                 fontsize=10)
    ax.set_ylim(0, 1.15)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower left", framealpha=0.9)

    # (b) surface temperature
    ax = axes[0, 1]
    ax.plot(exp_T["time_s"], exp_T["T_surface_K"], "o-", lw=2.0, ms=3.2,
            color="#000000", label="Park experiment", zorder=6)
    for src, c in (("of3d", "#7f7f7f"), ("ofax", "#b0b0b0")):
        d = of_T[src]
        ax.plot(d["time_s"], d["Ts_solid_surface_K"], lw=1.2, ls="--", color=c,
                label=f"OF/{src}")
    for tag, lab, c in LEGS:
        s = our_series(tag).get("TS_surface_point")
        if s:
            ax.plot(s[0], s[1], lw=1.6, color=c, label=lab)
    ax.axhline(688.0, ls=":", lw=1.0, color="0.4")
    ax.text(5, 690, "furnace 688 K", fontsize=7.5, color="0.4")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("T_surface (K)")
    ax.set_title("(b) the particle shell", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)

    # (c) core temperature
    ax = axes[1, 0]
    ax.plot(exp_T["time_s"], exp_T["T_center_K"], "o-", lw=2.0, ms=3.2,
            color="#000000", label="Park experiment", zorder=6)
    for src, c in (("of3d", "#7f7f7f"), ("ofax", "#b0b0b0")):
        d = of_T[src]
        ax.plot(d["time_s"], d["Ts_solid_center_K"], lw=1.2, ls="--", color=c,
                label=f"OF/{src}")
    for tag, lab, c in LEGS:
        s = our_series(tag).get("TS_center_point")
        if s:
            ax.plot(s[0], s[1], lw=1.6, color=c, label=lab)
    ax.axhline(688.0, ls=":", lw=1.0, color="0.4")
    ax.set_xlabel("t (s)")
    ax.set_ylabel("T_center (K)")
    ax.set_title("(c) the particle core -- where the exotherm should show", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, loc="lower right", framealpha=0.9)

    # (d) summary bars
    ax = axes[1, 1]
    exp_final = float(exp_m["m_over_m0"][-1])
    rows = [("Park experiment", exp_final,
             float(np.nanmax(exp_T["T_surface_K"])),
             float(np.nanmax(exp_T["T_center_K"])), 0.0, "#000000")]
    for src in ("of3d", "ofax"):
        d, dt = of[src], of_T[src]
        tot = d["m_wood_kg"] + d["m_char1_kg"] + d["m_char_kg"]
        rows.append((f"OF/{src}", float(tot[-1] / d["m_total_kg"][0]),
                     float(np.nanmax(dt["Ts_solid_surface_K"])),
                     float(np.nanmax(dt["Ts_solid_center_K"])), 0.0, "#7f7f7f"))
    for tag, lab, c in LEGS:
        got = our_total(tag)
        s = our_series(tag)
        if got is None or "TS_center_point" not in s:
            continue
        rows.append((lab, float(got[1][-1]),
                     float(np.nanmax(s["TS_surface_point"][1])),
                     float(np.nanmax(s["TS_center_point"][1])),
                     float(got[2][-1]), c))
    xs = np.arange(len(rows))
    w = 0.2
    ax.bar(xs - 1.5 * w, [r[1] for r in rows], w, label="mass left /m0", color="#4c72b0")
    ax.bar(xs - 0.5 * w, [r[2] for r in rows], w, label="T_surface peak", color="#dd8452")
    ax.bar(xs + 0.5 * w, [r[3] for r in rows], w, label="T_center peak", color="#c44e52")
    ax.bar(xs + 1.5 * w, [r[4] for r in rows], w, label="LBM exported /m0", color="#8c564b")
    for x, r in zip(xs, rows):
        ax.text(x - 1.5 * w, r[1] + 8, f"{r[1]:.2f}", ha="center", fontsize=6.5)
        ax.text(x + 0.5 * w, r[3] + 8, f"{r[3]:.0f}", ha="center", fontsize=6.5)
    ax.set_xticks(xs)
    ax.set_xticklabels([r[0] for r in rows], fontsize=7.5, rotation=12)
    ax.set_ylabel("value")
    ax.set_ylim(0, max(r[3] for r in rows) * 1.25)
    ax.set_title("(d) summary: mass left, shell peak, core peak, export", fontsize=10)
    ax.grid(alpha=0.25, axis="y")
    ax.legend(fontsize=7)

    fig.suptitle(f"{LEVEL} K macro-TGA: the experiment is the ground truth, "
                 "OF is a model", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = out / "exp_vs_of_lbm.png"
    fig.savefig(p, dpi=150)
    print(f"wrote {p}")

    print(f"\n{'leg':<26}{'m_left/m0':>11}{'exp ratio':>11}{'T_surf pk':>11}"
          f"{'T_ctr pk':>10}{'core-surf':>11}{'exported':>10}")
    for name, m, ts, tc, ex, _ in rows:
        er = m / exp_final if exp_final else float("nan")
        print(f"{name:<26}{m:>11.4f}{er:>11.3f}{ts:>11.1f}{tc:>10.1f}"
              f"{tc - ts:>11.1f}{ex:>10.3f}")

    summary = {"level_K": LEVEL, "experiment_final_mass_over_m0": exp_final,
               "rows": [{"leg": r[0], "mass_left_over_m0": r[1],
                         "ratio_to_experiment": r[1] / exp_final,
                         "T_surface_peak_K": r[2], "T_center_peak_K": r[3],
                         "core_minus_surface_K": r[3] - r[2],
                         "lbm_exported_over_m0": r[4]} for r in rows]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2),
                                      encoding="utf-8")
    print(f"\nwrote {out / 'summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

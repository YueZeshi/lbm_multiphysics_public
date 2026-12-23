"""Centre and surface temperature, conversion and yield: does faithful land nearer exp?

The user's goal for this arm is stated: get closer to the experiment. So this
figure is built around the experiment's own curves rather than around our arms --
the experiment is drawn first and heaviest, and the arms are read against it.

Three panels per temperature, because "closer to exp" has three separate meanings
here and they can move in different directions:

    temperature   Ts centre and Ts surface, against the experiment's same two
                  probes and OF's own. The centre-to-surface difference is the
                  quantity the experiment constrains most directly (it peaks near
                  369 K at 879 K).
    conversion    X = 1 - wood/wood0 globally, and the centre's own conversion.
                  The experiment cannot separate these; OF can, and does.
    yield         the terminal solid, normalised the way the anchors file does it,
                  with the experiment's value as the reference line.

Values are read from the sampling CSVs and the archive anchors file, never
hand-typed -- this repo has already been burned once by a hand-typed reference
table, and the anchors file is the record of record.

The relative error against the experiment is printed for the yield, since that is
the number the benchmark is actually scored on and the one worth watching between
arms.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "experiments"))
from sweep_leg_guard import read_series  # noqa: E402

REF = ROOT / "data" / "reference" / "park_macro_tga"
ANCHORS = ROOT / "_viz_flow_attribution" / "sweep" / "sweep_anchors.csv"

ARMS = [("committed (const nu, u=0.005)", "sampling_ofcp_T879", "#1f77b4"),
        ("OF-faithful (Sutherland, u=0.01)", "sampling_ofcp_T879_offaith", "#d62728"),
        ("faithful + darcy-high 6e10", "sampling_ofcp_T879_offaith_dh", "#2ca02c")]
T = "879"
FURN = 879.0


def load_of():
    p = REF / f"{T}K" / "of3d" / "temperature_probes_1s.csv"
    header, rows = None, []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s:
            continue
        if s.startswith("#"):
            if header is None:
                body = re.split(r"\(\s*[A-Za-z0-9]", s.lstrip("#").strip(), 1)[0]
                body = re.split(r"\s{2,}", body.strip())[0]
                cand = [x.strip().strip("'\"") or "?" for x in body.split(",")]
                if len(cand) > 1 and all(
                        re.fullmatch(r"[A-Za-z_][A-Za-z0-9_.]*", c) for c in cand):
                    header = cand
            continue
        rows.append([x.strip() for x in s.split(",")])
    n = max(len(r) for r in rows)
    header = (header or [])[:n] or [f"c{i}" for i in range(n)]
    arr = np.array([[float(x) if x not in ("", "-") else np.nan
                     for x in (r + ["nan"] * n)[:n]] for r in rows])
    return {header[i]: arr[:, i] for i in range(n)}


def load_exp():
    p = REF / f"{T}K" / "experiment" / "temperature_park.csv"
    header, rows = None, []
    for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        rows.append([x.strip() for x in s.split(",")])
    n = max(len(r) for r in rows)
    arr = np.array([[float(x) for x in (r + ["nan"] * n)[:n]] for r in rows])
    return arr


def anchors_value(T, col):
    if not ANCHORS.exists():
        return None
    rows = list(csv.DictReader(
        [l for l in ANCHORS.read_text(encoding="utf-8-sig").splitlines()
         if l and not l.startswith("#")]))
    for r in rows:
        # the column is `leg_Tf_K`; `T_K`/`T` do not exist, and matching on them
        # found no row at all, which made every reference silently None
        if str(r.get("leg_Tf_K", "")).strip().startswith(str(T)):
            try:
                return float(r[col])
            except (KeyError, ValueError):
                return None
    return None


def ser(d, stem):
    t, v = read_series(ROOT / d, stem)
    return (None, None) if t is None else (np.array(t), np.array(v))


fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.9))

# ---- temperature
ax = axes[0]
of = load_of()
exp = load_exp()
ax.plot(exp[:, 0], exp[:, 1], lw=2.6, color="k", label="EXPERIMENT surface")
ax.plot(exp[:, 0], exp[:, 2], lw=2.6, color="k", ls="--", label="EXPERIMENT centre")
ax.plot(of["time_s"], of["Ts_solid_surface_K"], lw=1.5, color="0.55", ls=":",
        label="OF surface")
ax.plot(of["time_s"], of["Ts_solid_center_K"], lw=1.5, color="0.75", ls="-.",
        label="OF centre")
for lab, d, col in ARMS:
    tc, Tsc = ser(d, "TS_center_point")
    ts, Tss = ser(d, "TS_surface_point")
    if tc is None:
        continue
    ax.plot(tc, Tsc, lw=2.1, color=col, label=f"{lab}\ncentre")
    ax.plot(ts, Tss, lw=1.6, color=col, ls="--", alpha=.85,
            label=f"{lab}\nsurface")
ax.axhline(FURN, color="k", ls="--", lw=1.0, alpha=.6)
ax.set_xlabel("t [s]")
ax.set_ylabel("T [K]")
ax.set_title("Temperature: centre and surface", fontsize=11.5, weight="bold",
             loc="left")
ax.grid(alpha=.3)
ax.legend(fontsize=6.6, ncol=2, loc="lower right")
ax.set_xlim(0, 500)

# ---- conversion
ax = axes[1]
for lab, d, col in ARMS:
    tc, wg = ser(d, "wood_S_global_integral")
    _, wc = ser(d, "wood_center_point")
    if tc is None:
        continue
    ax.plot(tc, 1 - wg / wg[0], lw=2.2, color=col, label=f"{lab}\nX wood global")
    if wc is not None:
        ax.plot(tc, 1 - wc / wc[0], lw=1.6, color=col, ls="--", alpha=.85,
                label=f"{lab}\nX wood centre")
ax.set_xlabel("t [s]")
ax.set_ylabel("conversion X = 1 - wood/wood(0)")
ax.set_title("Conversion, global and at the centre", fontsize=11.5,
             weight="bold", loc="left")
ax.grid(alpha=.3)
ax.set_ylim(-0.02, 1.05)
ax.legend(fontsize=6.6, ncol=2, loc="lower right")
ax.set_xlim(0, 500)

# ---- yield, against the experiment
ax = axes[2]
# the anchors file's column names: `park_char_mf` is the experiment's own char
# mass fraction and is the ONLY measured number in this comparison; there is no
# `exp_char_plus_inter_m0` column, and asking for one silently returned None,
# which is why the first version's legend came up empty.
exp_y = anchors_value(T, "park_char_mf")
of_y = anchors_value(T, "of3d_char_m0")
bars, labels, cols = [], [], []
for lab, d, col in ARMS:
    tc, cg = ser(d, "char_S_global_integral")
    _, ig = ser(d, "intermediate_S_global_integral")
    if tc is None or ig is None:
        continue
    # the anchor convention is the TERMINAL SOLID, char PLUS intermediate: this
    # mechanism set runs wood -> intermediate -> char, so a leg mid-conversion can
    # hold most of its mass as intermediate and almost no char. Reading `char`
    # alone understates the solid and made the first version of this panel compare
    # the wrong quantity against the experiment.
    _, wg = ser(d, "wood_S_global_integral")
    y = (cg[-1] + ig[-1]) / wg[0]
    bars.append(y)
    labels.append(lab)
    cols.append(col)
    print(f"  {lab:<34s} terminal (char+inter)/wood0 = {y:.6e}"
          + (f"   vs exp {exp_y:.6e}  ({y / exp_y - 1:+.2%})" if exp_y else ""))
if of_y:
    ax.axhline(of_y, color="0.45", ls=":", lw=1.6, label=f"OF  {of_y:.4e}")
if exp_y:
    ax.axhline(exp_y, color="k", ls="--", lw=1.9, label=f"EXPERIMENT  {exp_y:.4e}")
x = np.arange(len(bars))
ax.bar(x, bars, color=cols, width=.6)
ax.set_xticks(x)
ax.set_xticklabels([l.replace(" (", "\n(") for l in labels], fontsize=7.4)
ax.set_ylabel("terminal char / initial wood")
ax.set_title(f"Yield at {T} K, against the experiment", fontsize=11.5,
             weight="bold", loc="left")
ax.grid(alpha=.3, axis="y")
ax.legend(fontsize=8.2)

fig.suptitle(f"879 K: does the OF-faithful arm land nearer the experiment?",
             fontsize=14, y=.985)
fig.text(.5, .938,
         "The experiment is drawn heaviest. The faithful arm changes two "
         "registered debts at once -- inlet 0.005->0.01 m/s and gas viscosity "
         "constant->Sutherland (7.22x at 879 K) -- with the drag untouched; the "
         "third arm adds the Zuk Darcy value on the stable lane.",
         ha="center", fontsize=9.4, color="0.3")
fig.tight_layout(rect=(0, 0, 1, .925))
OUT = ROOT / "_viz_flow_attribution" / "sweep"
OUT.mkdir(parents=True, exist_ok=True)
p = OUT / "curves_offaithful_vs_committed.png"
fig.savefig(p, dpi=118)
print()
print("[plot] wrote", p.relative_to(ROOT))
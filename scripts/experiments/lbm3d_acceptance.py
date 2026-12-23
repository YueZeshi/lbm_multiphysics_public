"""Acceptance battery for the 3D pyrolysis legs (LBM3D vs ax).

Role
    Turn the archived park6 legs into one machine-checkable verdict: does LBM3D agree
    with the ax twin, and does the disagreement shrink with dx in the way the two
    formats imply (a sign flip across the measured bracket, with the target point
    inside tolerance)?

Callers
    Manual evidence runs (README 8.90). No solver code depends on it.

Modes:

    --measure   read run directories (needs runs/, gitignored) and write the committed
                CSV of readings. Each leg is given as --leg LABEL=DIR, where LABEL may
                carry the mesh as a ':0.8mm' suffix and DIR is the sampler directory
                holding the TS_center_point.csv family.
    --check     read that CSV and print PASS / FAIL / PENDING per criterion, plus a scope
                note: the comparison mesh sits inside each format's own grid error (8..35x
                the tolerance), so a pass is reproducibility at that mesh, not convergence.
    --finalize  seam-check every leg, rewrite the table, then judge it.  --battery picks
                which leg set and which table: 't783' (README 8.90, the default), 't879'
                (the 879 K recheck of audit 5.1) or 't783a' (the same 783 K legs on the
                analytic deposition book, judged by C-A1/C-A2 instead of C1/C2 -- see
                _evaluate's closure argument and design 8.15.3).  --leg overrides the list.
    --pivot     same-mesh comparison: ax and 3D on the SAME dx, no chord, no interpolation.
    --equalx    matched-conversion comparison: both legs interpolated onto a common X grid,
                so the ignition clock is removed instead of being sampled at one phase.
                Diagnostic only -- it prints the clock offset and the temperatures at
                matched X, and judges nothing.

Exit codes: 0 every criterion passes, 1 a criterion fails (PENDING counts as not yet
proven, so also 1), 2 NO TEETH (fewer than three legs, no ax reference, unparsable CSV) or
NOT JUDGEABLE (every criterion is recorded/superseded, so the battery judges nothing).

Sampler CSVs carry two header lines (a '#,"LBM simulation: ..."' banner and the column
names), so data starts on the third line.  That banner also carries the run's dx, which is
compared against the dx in the leg's label: a label that disagrees with the run would move the
C3 target onto the wrong mesh without failing anything, so measure() refuses it.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import re
import sys
from pathlib import Path

SERIES = (
    ("TS_center", "TS_center_point.csv"),
    ("TF_center", "TF_center_point.csv"),
    ("TS_surface", "TS_surface_point.csv"),
    ("TF_surface", "TF_surface_point.csv"),
    ("wood_S", "wood_S_global_integral.csv"),
)

FIELDS = ("label", "dx_m", "t_s", "TS_center", "TF_center", "TS_surface", "TF_surface", "X_pct")

# 校准来源（README 8.90）：1 mm 腿的离散化偏差实测 TS_center +9.476 K、X +4.120 pp。
# 容差取该偏差的 1/4 与 1/3 —— 不是随手挑的圆整值，且已被 0.66 mm 腿的符号翻转证明可达成。
TOL_TS_CENTER = 2.0
TOL_X_PP = 1.5
TARGET_DX = 8.0e-4
TARGET_BAND = 0.12

# 判据口径（design 8.15.3，R86 翻极性而不删腿）：掩码簿记时代（2026-11-21 .. 2026-11-25）的判据是
# C1/C2 —— 要求跨网格反号、零点落在括号内。解析簿记（8112658d 起是 3D 缺省）下两个网格同号且都很
# 小（1.0 mm -0.083 K、0.80 mm +0.487 K），没有零点可找；C1/C2 记 RECORDED，改由 C-A1/C-A2 用同一对
# 绝对容差在**每个** 3D 网格上判。容差与 C1/C2 同源（1 mm 离散偏差的 1/4 与 1/3）。
ANALYTIC_BATTERIES = {"t783a"}
CA_TS_CENTER = 2.0
CA_X_PP = 1.5

# Printed with every verdict, pass or fail.  acceptance_grid_convergence.py measures each
# format's own distance to its dx -> 0 limit at the comparison mesh: 18.5..37.9 K (3D) and
# 30.8..70.0 K (ax) on TS_center and TF_center, i.e. 9..19x and 15..35x the 2 K tolerance.  A verdict that hid this
# would be read as "the two codes converge to the same answer", which it does not show.
SCOPE_NOTE = (
    "SCOPE: C3/C4 compare the two formats on the SAME mesh. Each format's own grid error at",
    "  that mesh dwarfs the 2 K tolerance by 9..19x: 18..38 K (3D) and 13..29 K (ax, and that",
    "  only on TF_surface -- ax reverses along dx elsewhere, audit 5.22) -- so a pass certifies",
    "  reproducibility at that mesh, not convergence to a common limit",
    "  (acceptance_grid_convergence.py, audit 5.12).",
)

# Printed with every verdict, pass or fail.  The battery compares us with of3d, but the SAME
# reference case ships a second format (ofax: pjzuk fork on ESI v2606, 4180-cell wedge sector)
# whose rim differs from of3d by -117 / -146 / -145 K at 20 / 50 / 150 s (783 K) and by
# -5.9 pp in X_mass, while the two agree to +0.72 K at the centre (audit 5.208,
# scripts/experiments/ref_cross_format.py).  So every surface criterion here answers "do we
# look like of3d", not "is our surface temperature right"; the reference's own reproducibility
# is 4..5x the 30 K band it is judged in.
REFERENCE_FLOOR = (
    "FLOOR: the surface criteria below are of3d-relative. The reference ships a second format",
    "  (ofax: pjzuk fork on ESI v2606, 4180-cell wedge) that differs from of3d by -117.32 /",
    "  -146.40 / -145.39 K at 20 / 50 / 150 s and by -5.887 pp in X_mass (audit 5.208,",
    "  ref_cross_format.py); the two agree to +0.72 K at the centre, so centre and X criteria",
    "  do not inherit this floor.",
)

# Printed with every pivot verdict.  ax own dx response is not monotonic (audit 5.22): the
# same case at 0.8 / 0.9 / 1.0 mm reads TS_center 435.086 / 458.792 / 452.423 K, a 23.7 K
# spread that is 12x the 2 K tolerance.  So a single-mesh C5/C6 reading mixes the format
# difference with the ax reference mesh error, and says nothing about the continuum.
PIVOT_SCOPE = (
    "SCOPE: C5/C6 hold dx fixed, but the ax reference own mesh error does not vanish there:",
    "  ax TS_center reads 435.086 / 458.792 / 452.423 K at 0.8 / 0.9 / 1.0 mm (23.7 K spread,",
    "  and non-monotonic), 12x the 2 K tolerance (audit 5.22). A FAIL here says the two codes",
    "  differ at THIS mesh pair; it does not locate the difference in the continuum limit.",
)


def _rows(path):
    """Return [(t, value)] from a sampler CSV, skipping the banner and the column names."""
    if not path.is_file():
        return []
    out = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines()[2:]:
        parts = ln.strip().split(",")
        if len(parts) < 2:
            continue
        try:
            out.append((float(parts[0]), float(parts[1])))
        except ValueError:
            continue
    return out


def _at(rows, t_target):
    """Last sample at or before t_target, so a partial leg still reports the span it has."""
    hit = None
    for t, v in rows:
        if t <= t_target + 1.0e-9:
            hit = (t, v)
    return hit


def _label_dx(label):
    """dx the label claims, in metres (0.0 when the label carries no ':0.8mm' suffix)."""
    dx = 0.0
    for part in label.split(":"):
        if part.endswith("mm"):
            try:
                dx = float(part[:-2]) * 1.0e-3
            except ValueError:
                pass
    return dx


def _banner_dx(run_dir):
    """dx the sampler itself printed in the CSV banner, or None when there is no banner."""
    path = _sampler_dir(run_dir) / "TS_center_point.csv"
    if not path.is_file():
        return None
    try:
        head = path.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return None
    if not head:
        return None
    hit = re.search(r"dx=([0-9.eE+-]+)", head[0])
    if hit is None:
        return None
    try:
        return float(hit.group(1))
    except ValueError:
        return None


def _mesh_labels(legs):
    """Reconcile every label's dx with the dx the run itself printed.

    The label is the only thing that tells measure() which physical point a reading belongs to,
    so a label that disagrees with the run (a typo, or a config whose DX was edited after the
    run) silently moves the C3 target and can make it pass on the wrong mesh.  The sampler
    banner carries the real dx, so compare the two and refuse rather than guess.
    """
    for label, run_dir, dx in legs:
        if dx <= 0.0:
            continue
        banner = _banner_dx(run_dir)
        if banner is None:
            print(f"NO TEETH: leg {label} has no 'dx=' in its sampler banner under {run_dir}, "
                  f"so the mesh in the label cannot be verified")
            return 2
        rel = abs(banner - dx) / dx
        print("  dx %-16s label=%.6g m  banner=%.6g m  rel=%.2e" % (label, dx, banner, rel))
        if rel > DX_REL_TOL:
            print(f"NO TEETH: leg {label} claims dx={dx:.6g} m but the run printed "
                  f"dx={banner:.6g} m (relative {rel:.2e} > {DX_REL_TOL:g}) -- the label and the "
                  f"mesh disagree, so every C3/C4 reading from it points at the wrong cell")
            return 2
    return 0


def _sampler_dir(run_dir):
    """Directory that actually holds the sampler CSVs.

    A leg can be addressed as the sampler directory itself or as the case directory above it
    (the sampler writes into <output_dir>/<case name>).  Accepting only one of the two makes a
    leg path one level too high read as "no banner", which looks like a broken run rather than a
    wrong path.  A directory with several case subdirs is ambiguous and is returned unchanged.
    """
    root = Path(run_dir)
    if (root / "TS_center_point.csv").is_file():
        return root
    hits = sorted(root.glob("*/TS_center_point.csv"))
    return hits[0].parent if len(hits) == 1 else root


def _leg_row(label, run_dir, t_target, dx, t_tol=1.0e-6):
    values = {}
    used_t = None
    root = _sampler_dir(run_dir)
    for name, fname in SERIES:
        hit = _at(_rows(root / fname), t_target)
        if hit is None:
            print(f"SKIP {label}: no sample at or under t={t_target} for {fname}")
            return None
        values[name] = hit[1]
        used_t = hit[0] if used_t is None else min(used_t, hit[0])
    if abs(used_t - t_target) > t_tol:
        print(f"SKIP {label}: latest sample is t={used_t:.6f} s but the battery asks for "
              f"t={t_target:.6f} s (tolerance {t_tol:g}) -- the leg is not finished")
        return None
    masses = _rows(root / "wood_S_global_integral.csv")
    mass0 = masses[0][1] if masses else 0.0
    if mass0 <= 0.0:
        print(f"SKIP {label}: initial wood mass is {mass0!r}, cannot form a conversion")
        return None
    return {
        "label": label,
        "dx_m": f"{dx:.6e}",
        "t_s": f"{used_t:.6e}",
        "TS_center": f"{values['TS_center']:.6f}",
        "TF_center": f"{values['TF_center']:.6f}",
        "TS_surface": f"{values['TS_surface']:.6f}",
        "TF_surface": f"{values['TF_surface']:.6f}",
        "X_pct": f"{100.0 * (1.0 - values['wood_S'] / mass0):.6f}",
    }


def _mass_baseline(rows_by_leg):
    """Check the conversion baseline: every leg must start at t=0 with the same wood mass.

    X = 1 - m/m0 reads m0 from the leg's *first* sample, so a leg whose CSV was truncated at the
    head silently measures against the mass at that later time: every X on it is understated,
    and an understated 3D X is exactly what makes C4 pass for the wrong reason.  The initial
    mass is a geometric quantity (rho_matrix * volume fraction * volume), so it is identical on
    every leg of one battery regardless of dx; the two formats agree to 8.6e-8 relative.
    """
    baselines = []
    for label, run_dir in rows_by_leg:
        masses = _rows(_sampler_dir(run_dir) / "wood_S_global_integral.csv")
        if not masses:
            print(f"NO TEETH: leg {label} has no wood_S_global_integral.csv")
            return 2
        baselines.append((label, masses[0][0], masses[0][1]))
    for label, t_first, mass0 in baselines:
        print("  m0 %-16s t_first=%8.3f s  m0=%.10e" % (label, t_first, mass0))
        if t_first > HEAD_TOL_S:
            print(f"NO TEETH: leg {label} starts at t={t_first:.3f} s, so its m0 is the mass at "
                  f"that later time (tolerance {HEAD_TOL_S:g} s) -- every X on it would be "
                  f"measured against the wrong baseline")
            return 2
    masses = [m for _, _, m in baselines]
    mean = sum(masses) / len(masses)
    spread = (max(masses) - min(masses)) / mean if mean > 0.0 else 0.0
    if spread > M0_REL_TOL:
        print(f"NO TEETH: initial wood mass differs across legs by {spread:.3e} relative "
              f"(tolerance {M0_REL_TOL:g}) -- the legs are not the same particle")
        return 2
    return 0


def measure(args):
    if not args.leg:
        # Without this the leg loop below runs zero times and the report blames the data
        # ("fewer than two legs produced a reading") instead of the missing argument.
        print("NO TEETH: measure needs at least one --leg LABEL=DIR (it reads only the legs "
              "you name; finalize fills them from the battery)")
        return 2
    legs = []
    for spec in args.leg:
        if "=" not in spec:
            print(f"NO TEETH: --leg expects LABEL=DIR, got {spec!r}")
            return 2
        label, _, run_dir = spec.partition("=")
        legs.append((label, run_dir, _label_dx(label)))
    rc = _mesh_labels(legs)
    if rc != 0:
        return rc
    rows = []
    used = []
    missing = []
    for label, run_dir, dx in legs:
        row = _leg_row(label, run_dir, args.t, dx, args.t_tol)
        if row is not None:
            rows.append(row)
            used.append((label, run_dir))
        else:
            missing.append(label)
    if missing:
        # Dropping a leg silently is worse than refusing: the surviving rows still bracket the
        # crossing, so `check` would judge a battery that quietly got smaller and could even
        # print ACCEPTED while the dropped leg was the one that failed.
        print("NO TEETH: %s produced no reading at t=%g s; the table was left untouched "
              "(a battery table that silently drops a leg would be judged as if the battery "
              "were smaller)" % (", ".join(missing), args.t))
        return 2
    if len(rows) < 2:
        print("NO TEETH: fewer than two legs produced a reading")
        return 2
    rc = _mass_baseline(used)
    if rc != 0:
        return rc
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out} with {len(rows)} legs at t={args.t}")
    for row in rows:
        print("  %-16s dx=%.2f mm  t=%.3f s  TS_center=%.3f  TF_surface=%.3f  X=%.3f %%"
              % (row["label"], float(row["dx_m"]) * 1e3, float(row["t_s"]),
                 float(row["TS_center"]), float(row["TF_surface"]), float(row["X_pct"])))
    return 0


def _load_check(path):
    with Path(path).open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows = [r for r in reader if r.get("label")]
    if not rows:
        return []
    for row in rows:
        for key in ("dx_m", "t_s", "TS_center", "TF_center", "TS_surface", "TF_surface", "X_pct"):
            row[key] = float(row[key])
    return rows


def _quadratic_crossing(points, hint_mm=None):
    """Root of the quadratic through (dx_m, delta), in metres, when one lies inside the bracket.

    C2 asks whether the offset changes sign between two meshes and `_zero_crossing` answers it
    with a straight line through exactly two points.  Once three meshes exist, that line is a
    model choice rather than a measurement: a curved offset(dx) can put the two-point number
    somewhere the data does not support.  This returns the root of the quadratic through all the
    points (dx in mm, to keep the Vandermonde well conditioned) so the report can print both
    numbers side by side.  It is a diagnostic -- the verdict stays on the registered C2 rule.
    """
    pts = sorted(points, key=lambda p: p[0])
    if len(pts) < 3:
        return None
    (x0, y0), (x1, y1), (x2, y2) = [(p[0] * 1e3, p[1]) for p in (pts[0], pts[1], pts[-1])]
    if len({x0, x1, x2}) < 3:
        return None
    d0 = (x0 - x1) * (x0 - x2)
    d1 = (x1 - x0) * (x1 - x2)
    d2 = (x2 - x0) * (x2 - x1)
    a = y0 / d0 + y1 / d1 + y2 / d2
    b = -(y0 * (x1 + x2) / d0 + y1 * (x0 + x2) / d1 + y2 * (x0 + x1) / d2)
    c = y0 * x1 * x2 / d0 + y1 * x0 * x2 / d1 + y2 * x0 * x1 / d2
    if a == 0.0:
        return None
    disc = b * b - 4.0 * a * c
    if disc < 0.0:
        return None
    roots = [(-b + s * disc ** 0.5) / (2.0 * a) for s in (1.0, -1.0)]
    inside = [r for r in roots if x0 <= r <= x2]
    if not inside:
        return None
    if hint_mm is not None:
        return min(inside, key=lambda r: abs(r - hint_mm)) * 1e-3
    return min(inside, key=lambda r: abs(r - 0.5 * (x0 + x2))) * 1e-3


def _zero_crossing(dx_a, val_a, dx_b, val_b):
    """dx where a linear fit through two points changes sign, or None."""
    if val_a == val_b:
        return None
    return dx_a + (dx_b - dx_a) * val_a / (val_a - val_b)


# (label, sampler dir, skip_head).  Every leg relaxes from 305 K into the 783 K gas and that
# transient leaves a curvature residual of ~0.8 K/s at t = 5-6 s (measured 0.806 on the 1.0 mm
# leg, 0.774 on the 0.8 mm leg), above the 0.5 K/s floor -- so the head window has to cover
# t <= 9 s on all four legs, not just the newest one.  The real 2026-11-20 seam was at t = 17 s,
# so it stays inside the window.
DEFAULT_SKIP_HEAD = 9

# Conversion baseline guards (see _mass_baseline): a sampler CSV has one row per second, so a
# first sample later than half a second means the head was cut.  M0_REL_TOL is 50x the measured
# format-to-format difference (8.6e-8) and far below the ->1% effect of any real truncation.
HEAD_TOL_S = 0.5
M0_REL_TOL = 5.0e-3

# A label's dx is printed to 3-4 significant digits in the sampler banner ('dx=0.00066'),
# so the two agree exactly when they describe the same mesh; 1e-6 catches a real mismatch
# (0.8 mm labelled as 1 mm is 25 % off) without tripping on the banner's own rounding.
DX_REL_TOL = 1.0e-6

DEFAULT_LEGS = (
    ("ax:1.0mm", "runs/_axprobe/T783_ax150_eqdepth/T783", 9),
    ("3d:1.0mm", "runs/park6_six/T783_3d150/T783", 9),
    ("3d:0.66mm", "runs/_mesh_open/T783_3d150_dx0p66_v2/T783", 9),
    ("3d:0.80mm", "runs/_mesh_open/T783_3d150_dx0p80c/T783", 9),
)

# The 879 K recheck battery (audit 5.1).  Its surface columns are recorded but do not take
# part in the verdict -- at t = 150 s that leg is inside the ignition pulse (README 8.57 peaks
# at +148.5 K) and a single-grid surface temperature is not a convergent quantity (audit 4.2).
T879_LEGS = (
    ("ax:1.0mm", "runs/park6_long/T879_ax300", 9),
    ("3d:1.0mm", "runs/park6_long/T879_3d300", 9),
    ("3d:0.66mm", "runs/_mesh_open/T879_3d150_dx0p66b/T879", 9),
    ("3d:0.80mm", "runs/_mesh_open/T879_3d150_dx0p80/T879", 9),
)

# The analytic battery (t783a): the same 783 K closed-band leg set measured on the analytic
# deposition book, which is the 3D default since 8112658d.  The ax leg is unchanged (its book
# was always the analytic shell integral), so the pair is the operator-free comparison that
# design 8.15 pre-registers as C-A1/C-A2.
ANALYTIC_LEGS = (
    ("ax:1.0mm", "runs/_axchord783/T783", 9),
    ("3d:1.0mm", "runs/_an783/T783", 9),
    ("ax:0.80mm", "runs/_fv783axdx08c/T783", 9),
    ("3d:0.80mm", "runs/_an783dx08c/T783", 9),
)

# name -> (legs, default table).  Keeping the table next to the battery means a leg set and
# the readings it produces can never be paired with the other battery's CSV by accident.
BATTERIES = {
    "t783": (DEFAULT_LEGS, "tests/docs/experiments/park6_3d_2026-11-01/lbm3d_acceptance_legs.csv"),
    "t879": (T879_LEGS, "tests/docs/experiments/park6_3d_2026-11-01/"
                        "lbm3d_acceptance_legs_T879.csv"),
    "t783a": (ANALYTIC_LEGS, "tests/docs/experiments/park6_3d_2026-11-01/"
                         "lbm3d_acceptance_legs_analytic.csv"),
}


# Criteria one battery reads but does not judge.  879 K at t=150 s sits inside the ignition pulse
# (audit 5.1), so C3/C4 are printed with their numbers and kept out of the verdict: judging them
# would read a temperature column that only records as a FAIL, or hide a judged one behind it.
RECORD_ONLY = {"t879": ("C3", "C4")}

# A criterion whose object no longer exists on the live operator: the legs and their numbers stay
# (R86 -- flip the polarity, never delete the leg), the verdict becomes SUPERSEDED and stops
# counting as a FAIL.  Registered in the audit header notes of
# docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md:
#   note 6/7 -- the 3D deposition book default flipped to analytic (8112658d), so a sign flip of
#   the mask book (C1) and a crossing of its bracket (C2) have no live successor; the registered
#   replacement is C-A1/C-A2 on same-mesh legs, judged by battery t783a (design 8.15.3).
#   The t879 battery additionally lost its two finest legs (runs/_mesh_open is no longer on disk),
#   so nothing in it is judged any more: it reports and exits 2 (NOT JUDGEABLE), never ACCEPTED.
SUPERSEDED_CRITERIA = {"t879": ("C1", "C2")}
SUPERSEDED_BECAUSE = (
    "superseded-by-operator: the 3D default is the analytic deposition book since 8112658d, so a "
    "mask-book sign flip/crossing has no live object; replacement C-A1/C-A2 on same-mesh legs "
    "(battery t783a, design 8.15.3)"
)
NOT_JUDGEABLE = {
    "t879": (
        "the two finest 879 K legs (0.66/0.80 mm under runs/_mesh_open) are not on disk, C3/C4 are "
        "RECORD_ONLY (150 s sits in the ignition pulse, audit 5.1) and C1/C2 are "
        "superseded-by-operator, so this battery records numbers and judges nothing; the live "
        "criteria are C-A1..C-A3 (battery t783a)"
    ),
}
NOT_JUDGEABLE_FALLBACK = (
    "every criterion of this table is RECORDED/SUPERSEDED, so the run proves nothing either way"
)


def _closure_of(table):
    """Which deposition book the table was measured on.

    Analytic is the 3D default since 8112658d; a hand-made table (battery None) is judged on
    the mask book, which is what every 2026-11-21..2026-11-25 reading used.
    """
    return "analytic" if _battery_of(table) in ANALYTIC_BATTERIES else "mask"


def _battery_of(table):
    """Which battery owns this table path (by file name), or None for a hand-made table."""
    name = Path(table).name
    for battery, (_, table_path) in BATTERIES.items():
        if Path(table_path).name == name:
            return battery
    return None


def _seam_module():
    """Load segmented_seam_check.py without importing the package (it is a script)."""
    spec = importlib.util.spec_from_file_location(
        "lbm3d_acceptance_seam", Path(__file__).with_name("segmented_seam_check.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resolve_battery(args):
    """Pick the legs and the table for one battery, honouring explicit --leg / --out.

    Returns (leg specs, {run_dir: skip_head}, table path).  A caller that passes --leg takes
    over the leg list but still inherits the battery's table unless it also passes --out, so
    "judge these four directories" cannot silently overwrite the other battery's readings.
    """
    legs, table = BATTERIES[args.battery]
    specs = args.leg or ["%s=%s" % (label, run_dir) for label, run_dir, _ in legs]
    heads = {run_dir: head for _, run_dir, head in legs}
    return specs, heads, (args.out or table)


def finalize(args):
    """Validate each leg (seam + completeness), rewrite the table, then judge it.

    Three steps, in this order, because a table measured from a broken leg is worse
    than no table: (1) segmented_seam_check on every leg's sampler directory;
    (2) measure with the strict --t-tol so a leg that stopped early is refused;
    (3) check.  Returns 0 only when every step is clean and every criterion passes,
    1 when a leg or a criterion fails, 2 when nothing could be judged.
    """
    legs, heads, out = resolve_battery(args)
    worst = 0
    for spec in legs:
        label, _, run_dir = spec.partition("=" if "=" in spec else "")
        if not run_dir:
            print("NO TEETH: --leg expects LABEL=DIR, got %r" % spec)
            return 2
        print("== seam %s (%s)" % (label, run_dir))
        rc = _seam_module().check_dir(Path(run_dir), skip_head=heads.get(run_dir, DEFAULT_SKIP_HEAD))
        worst = max(worst, 1 if rc == 1 else 0)
    if worst:
        print("NOT ACCEPTED: a leg is not seam clean; the table was left untouched")
        return 1

    measure_args = argparse.Namespace(leg=legs, t=args.t, t_tol=args.t_tol, out=out)
    rc = measure(measure_args)
    if rc != 0:
        return rc
    check_args = argparse.Namespace(table=out, t_tol=1.0e-3)
    return check(check_args)


def _evaluate(rows, t_tol, record_only=(), closure="mask", superseded=()):
    """Judge a table of leg readings; shared by the terminal report and the markdown one.

    Both renderers must print the same verdicts: a markdown report that disagreed with `check`
    would be the exact failure this battery exists to prevent.
    """
    analytic = closure == "analytic"
    out = {"error": None, "rc": 0, "judged": 0, "legs": [], "verdicts": [], "diagnostics": [],
           "reference": None, "t_used": None, "t_spread": None}
    ax_rows = [r for r in rows if r["label"].lower().startswith("ax")]
    if not ax_rows:
        out["error"] = "no ax reference leg in the table"
        out["rc"] = 2
        return out
    three_d = sorted([r for r in rows if not any(r is a for a in ax_rows)],
                    key=lambda r: r["dx_m"])
    if len(three_d) < 2:
        out["error"] = "need at least two 3D meshes to bracket the crossing"
        out["rc"] = 2
        return out
    ax = ax_rows[0]
    # 同网格配对（design 8.15.1）：一个电池可以每个网格各带一条 ax 腿，C-A1/C-A2 用**同网格**的 ax
    # 腿作参照；某网格没有 ax 腿时回落到 ax 参照（C3/C4 一直是这个口径）。
    ax_by_dx = {round(r["dx_m"], 12): r for r in ax_rows}
    t_spread = max(r["t_s"] for r in rows) - min(r["t_s"] for r in rows)
    out["t_spread"] = t_spread
    if t_spread > t_tol:
        out["error"] = "legs are sampled at different times (spread %.6f s > %.6f): %s" % (
            t_spread, t_tol,
            ", ".join("%s@%.3f" % (r["label"], r["t_s"]) for r in rows))
        out["rc"] = 2
        return out
    out["reference"] = ax
    out["t_used"] = min(r["t_s"] for r in rows)
    for row in [ax] + three_d + ax_rows[1:]:
        mate = ax_by_dx.get(round(row["dx_m"], 12), ax)
        out["legs"].append({
            "label": row["label"], "dx_mm": row["dx_m"] * 1e3, "t_s": row["t_s"],
            "TS_center": row["TS_center"], "TF_center": row["TF_center"],
            "TS_surface": row["TS_surface"], "TF_surface": row["TF_surface"],
            "X_pct": row["X_pct"],
            "dTS_center": row["TS_center"] - mate["TS_center"],
            "dTF_center": row["TF_center"] - mate["TF_center"],
            "dTS_surface": row["TS_surface"] - mate["TS_surface"],
            "dTF_surface": row["TF_surface"] - mate["TF_surface"],
            "dX_pct": row["X_pct"] - mate["X_pct"],
        })

    lo, hi = three_d[0], three_d[-1]
    for crit, name, tol in (("C1", "TS_center", TOL_TS_CENTER), ("C2", "X_pct", TOL_X_PP)):
        d_lo = lo[name] - ax[name]
        d_hi = hi[name] - ax[name]
        flips = (d_lo * d_hi) < 0.0
        crossing = _zero_crossing(lo["dx_m"], d_lo, hi["dx_m"], d_hi) if flips else None
        inside = crossing is not None and lo["dx_m"] < crossing < hi["dx_m"]
        if analytic:
            # 解析簿记下两个网格同号且都很小：C1/C2 的对象（反号、零点）不存在。按 R86 记
            # RECORDED，判决交给下面的 C-A1/C-A2（design 8.15.3），旧腿与旧读数都留着。
            out["verdicts"].append((f"C1 sign flip {name}", "RECORDED",
                                   "superseded-by-operator (analytic book): %+.3f -> %+.3f"
                                   % (d_hi, d_lo)))
            out["verdicts"].append((f"C2 crossing inside bracket {name}", "RECORDED",
                                   "superseded-by-operator (analytic book): %s"
                                   % ("dx0=%.3f mm" % (crossing * 1e3) if crossing
                                      else "no crossing")))
        elif crit in superseded:
            # 掩码簿记时代的判据（C1 反号 / C2 括号内零点）：解析簿记成为 3D 缺省后其对象不存在，
            # 读数照旧打印、标签换 SUPERSEDED、不再计 FAIL（R86）。
            out["verdicts"].append((f"C1 sign flip {name}", "SUPERSEDED",
                                   "%+.3f -> %+.3f (mask book); %s"
                                   % (d_hi, d_lo, SUPERSEDED_BECAUSE)))
            out["verdicts"].append((f"C2 crossing inside bracket {name}", "SUPERSEDED",
                                   "%s (mask book); %s"
                                   % ("dx0=%.3f mm" % (crossing * 1e3) if crossing
                                      else "no crossing", SUPERSEDED_BECAUSE)))
        else:
            out["verdicts"].append((f"C1 sign flip {name}",
                                   "PASS" if flips else "FAIL",
                                   f"{d_hi:+.3f} -> {d_lo:+.3f}"))
            out["verdicts"].append((f"C2 crossing inside bracket {name}",
                                   "PASS" if inside else "FAIL",
                                   "dx0=%.3f mm" % (crossing * 1e3) if crossing
                                   else "no crossing"))
        if len(three_d) >= 3:
            pts = [(r["dx_m"], r[name] - ax[name]) for r in three_d]
            lin = None
            d_lo2, d_hi2 = pts[0][1], pts[-1][1]
            if d_lo2 * d_hi2 < 0.0:
                lin = _zero_crossing(pts[0][0], d_lo2, pts[-1][0], d_hi2)
            quad = _quadratic_crossing(pts, hint_mm=lin * 1e3 if lin else None)
            if quad is None:
                out["diagnostics"].append("quadratic crossing %-10s none inside the bracket "
                                          "(linear %s)"
                                          % (name, "%.3f mm" % (lin * 1e3) if lin else "none"))
            else:
                out["diagnostics"].append(
                    "quadratic crossing %-10s dx0q=%.3f mm  (linear %s, shift %+.3f mm)"
                    % (name, quad * 1e3, "%.3f mm" % (lin * 1e3) if lin else "none",
                       quad * 1e3 - (lin * 1e3 if lin else quad * 1e3)))

    if analytic:
        # C-A1/C-A2（design 8.15.1）：每个 3D 网格都用同一对绝对容差判一次 —— 0.80 mm 是注册的
        # C-A1、1.0 mm 是 C-A2，容差相同，所以对表里每个网格都判不会改变注册判据。
        for leg in three_d:
            mate = ax_by_dx.get(round(leg["dx_m"], 12), ax)
            d_ts = leg["TS_center"] - mate["TS_center"]
            d_x = leg["X_pct"] - mate["X_pct"]
            out["verdicts"].append(
                (f"C-A1 |dTS_center| <= {CA_TS_CENTER} K at {leg['dx_m'] * 1e3:.2f} mm",
                 "PASS" if abs(d_ts) <= CA_TS_CENTER else "FAIL",
                 "%+.3f K (%.0f%% of tolerance)"
                 % (d_ts, 100.0 * abs(d_ts) / CA_TS_CENTER)))
            out["verdicts"].append(
                (f"C-A2 |dX| <= {CA_X_PP} pp at {leg['dx_m'] * 1e3:.2f} mm",
                 "PASS" if abs(d_x) <= CA_X_PP else "FAIL",
                 "%+.3f pp (%.0f%% of tolerance)"
                 % (d_x, 100.0 * abs(d_x) / CA_X_PP)))

    near = min(three_d, key=lambda r: abs(r["dx_m"] - TARGET_DX))
    if abs(near["dx_m"] - TARGET_DX) > TARGET_BAND * TARGET_DX:
        out["verdicts"].append((f"C3 target dx={TARGET_DX * 1e3:.2f} mm measured",
                               "PENDING", "nearest leg is %.2f mm" % (near["dx_m"] * 1e3)))
    else:
        d_ts = near["TS_center"] - ax["TS_center"]
        d_x = near["X_pct"] - ax["X_pct"]
        # The tolerance is a chosen bar (audit 4: 1/4 and 1/3 of the 1 mm offsets), so report how
        # much of it the reading actually uses: a 5 % reading passes for any sane tolerance, a
        # 77 % reading passes only because this particular bar was drawn where it was.
        out["verdicts"].append((f"C3 |dTS_center| <= {TOL_TS_CENTER} K at target",
                               "RECORDED" if "C3" in record_only
                               else ("PASS" if abs(d_ts) <= TOL_TS_CENTER else "FAIL"),
                               "%+.3f K at %.2f mm vs %s (%.0f%% of tolerance)"
                               % (d_ts, near["dx_m"] * 1e3, ax["label"],
                                  100.0 * abs(d_ts) / TOL_TS_CENTER)))
        out["verdicts"].append((f"C4 |dX| <= {TOL_X_PP} pp at target",
                               "RECORDED" if "C4" in record_only
                               else ("PASS" if abs(d_x) <= TOL_X_PP else "FAIL"),
                               "%+.3f pp at %.2f mm vs %s (%.0f%% of tolerance)"
                               % (d_x, near["dx_m"] * 1e3, ax["label"],
                                  100.0 * abs(d_x) / TOL_X_PP)))

    # 判决只认 PASS/FAIL；RECORDED 与 SUPERSEDED 只记录。PENDING = 还没证明，与 FAIL 同档（exit 1）。
    # 一条被判判据都不剩时退 2（NOT JUDGEABLE）：与 NO TEETH 同一语义，「什么都判不了」不得读成
    # 「都过了」。
    statuses = [v for _, v, _ in out["verdicts"]]
    out["judged"] = sum(1 for v in statuses if v in ("PASS", "FAIL"))
    if any(v in ("FAIL", "PENDING") for v in statuses):
        out["rc"] = 1
    elif out["judged"] == 0:
        out["rc"] = 2
    else:
        out["rc"] = 0
    return out


def check(args):
    rows = _load_check(args.table)
    if not rows:
        print(f"NO TEETH: {args.table} is empty or unparsable")
        return 2
    battery = _battery_of(args.table)
    res = _evaluate(rows, args.t_tol, RECORD_ONLY.get(battery, ()),
                    closure=_closure_of(args.table),
                    superseded=SUPERSEDED_CRITERIA.get(battery, ()))
    if res["error"]:
        print("NO TEETH: " + res["error"])
        return res["rc"]
    ax = res["reference"]
    print(f"reference: {ax['label']} at t={ax['t_s']:.3f} s; "
          f"legs use t>={res['t_used']:.3f} s")
    print()
    head = "%-18s%9s%11s%11s%11s%11s%11s" % (
        "leg", "dx [mm]", "dTS_center", "dTF_center", "dTS_surf", "dTF_surf", "dX [pp]")
    print(head)
    print("-" * len(head))
    for leg in res["legs"]:
        print("%-18s%9.2f%11.3f%11.3f%11.3f%11.3f%11.3f" % (
            leg["label"], leg["dx_mm"], leg["dTS_center"], leg["dTF_center"],
            leg["dTS_surface"], leg["dTF_surface"], leg["dX_pct"]))
    print()
    if res["diagnostics"]:
        print("diagnostics (not part of the verdict):")
        for line in res["diagnostics"]:
            print("  " + line)
        print()
    bad = 0
    recorded = []
    superseded = []
    for label, verdict, detail in res["verdicts"]:
        print("%-42s %-8s %s" % (label, verdict, detail))
        if verdict == "RECORDED":
            recorded.append(label)
        elif verdict == "SUPERSEDED":
            superseded.append(label)
        elif verdict in ("FAIL", "PENDING"):
            bad += 1
    if recorded:
        print()
        print("recorded, not judged (battery pre-registration): " + ", ".join(recorded))
    if superseded:
        print()
        print("superseded, not judged: " + ", ".join(superseded))
        print("  " + SUPERSEDED_BECAUSE)
    print()
    for line in SCOPE_NOTE:
        print(line)
    print()
    for line in REFERENCE_FLOOR:
        print(line)
    print()
    if bad:
        print(f"NOT ACCEPTED: {bad} criterion/criteria not satisfied")
        return 1
    if not res["judged"]:
        print("NOT JUDGEABLE: " + NOT_JUDGEABLE.get(battery, NOT_JUDGEABLE_FALLBACK))
        return 2
    print("ACCEPTED: every criterion passed")
    return 0


def report(args):
    """Emit the markdown report of a table (README 8.90, audit 5)."""
    rows = _load_check(args.table)
    if not rows:
        print(f"NO TEETH: {args.table} is empty or unparsable")
        return 2
    res = _evaluate(rows, args.t_tol, RECORD_ONLY.get(_battery_of(args.table), ()),
                    closure=_closure_of(args.table),
                    superseded=SUPERSEDED_CRITERIA.get(_battery_of(args.table), ()))
    if res["error"]:
        print("NO TEETH: " + res["error"])
        return res["rc"]
    ax = res["reference"]
    cols = (
        ("leg", "%s"), ("dx [mm]", "%.2f"), ("TS_center [K]", "%.3f"),
        ("TF_center [K]", "%.3f"), ("TS_surface [K]", "%.3f"), ("TF_surface [K]", "%.3f"),
        ("X [%]", "%.4f"), ("dTS_center [K]", "%+.3f"), ("dTF_center [K]", "%+.3f"),
        ("dTS_surface [K]", "%+.3f"), ("dTF_surface [K]", "%+.3f"), ("dX [pp]", "%+.4f"),
    )
    body = []
    body.append("| " + " | ".join(c[0] for c in cols) + " |")
    body.append("|" + "|".join("---" for _ in cols) + "|")
    for leg in res["legs"]:
        is_ax = leg["label"].lower().startswith("ax")
        cells = []
        for i, (_, fmt) in enumerate(cols):
            if i == 0:
                cells.append(leg["label"])
            elif i == 1:
                cells.append(fmt % leg["dx_mm"])
            else:
                key = ("TS_center", "TF_center", "TS_surface", "TF_surface", "X_pct",
                       "dTS_center", "dTF_center", "dTS_surface", "dTF_surface",
                       "dX_pct")[i - 2]
                cells.append("--" if (is_ax and key.startswith("d")) else fmt % leg[key])
        body.append("| " + " | ".join(cells) + " |")

    out = []
    out.append(f"# 3D pyrolysis acceptance report ({Path(args.table).name})")
    out.append("")
    out.append("Generated by `scripts/experiments/lbm3d_acceptance.py report` from the readings "
               "table; every number below is recomputed from the sampling CSVs by `measure`, so "
               "no cell is transcribed by hand.")
    out.append("")
    out.append(f"Reference leg: `{ax['label']}` at t = {ax['t_s']:.3f} s. All legs sampled at "
               "the same time (spread %.3f ms, tolerance %.3f ms)."
               % (res["t_spread"] * 1e3, args.t_tol * 1e3))
    out.append("")
    out.append("## Legs")
    out.append("")
    out.extend(body)
    out.append("")
    if res["diagnostics"]:
        out.append("## Diagnostics (not part of the verdict)")
        out.append("")
        for line in res["diagnostics"]:
            out.append("- " + line)
        out.append("")
    out.append("## Reference floor")
    out.append("")
    for line in REFERENCE_FLOOR:
        out.append(line.strip() if not line.startswith("FLOOR") else "**" + line + "**")
    out.append("")
    out.append("## Criteria")
    out.append("")
    out.append("| criterion | verdict | detail |")
    out.append("|---|---|---|")
    for label, verdict, detail in res["verdicts"]:
        out.append(f"| {label} | {verdict} | {detail} |")
    out.append("")
    recorded = [lab for lab, v, _ in res["verdicts"] if v == "RECORDED"]
    if recorded:
        out.append("Recorded, not judged (battery pre-registration): " + ", ".join(recorded)
                   + ".")
        out.append("")
    superseded = [lab for lab, v, _ in res["verdicts"] if v == "SUPERSEDED"]
    if superseded:
        out.append("Superseded, not judged: " + ", ".join(superseded) + ".")
        out.append("")
        out.append(SUPERSEDED_BECAUSE + ".")
        out.append("")
    bad = sum(1 for _, v, _ in res["verdicts"] if v in ("FAIL", "PENDING"))
    if bad:
        out.append(f"**NOT ACCEPTED**: {bad} criterion/criteria not satisfied.")
    elif not res["judged"]:
        battery = _battery_of(args.table)
        out.append("**NOT JUDGEABLE**: "
                   + NOT_JUDGEABLE.get(battery, NOT_JUDGEABLE_FALLBACK) + ".")
    else:
        out.append("**ACCEPTED**: every criterion passed.")
    out.append("")
    text = "\n".join(out)
    if args.out:
        dst = Path(args.out)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        print(f"wrote {dst}")
    else:
        print(text)
    return res["rc"]


def pivot(args):
    """Same-mesh pivot: ax and 3D on the SAME dx, so there is no chord and no interpolation.

    C3/C4 read the 3D legs against the single ax leg at 1.0 mm.  That is a chord across two
    meshes: it can pass while the two formats still disagree at a matched mesh, because both
    drift by tens of kelvin per 0.2 mm (README 8.94).  This mode holds dx fixed on both sides --
    the only comparison that answers "do the two codes agree at this mesh?".

    --dx is checked against each sampler banner: a mislabelled leg would compare two different
    meshes and the answer moves by more than 10 K.
    """
    for label, run_dir in (("ax", args.ax_dir), ("3d", args.td_dir)):
        banner = _banner_dx(run_dir)
        if banner is None:
            print(f"NO TEETH: {label} leg has no sampler banner under {run_dir}")
            return 2
        if abs(banner / args.dx - 1.0) > DX_REL_TOL:
            print(f"NO TEETH: {label} leg banner says dx={banner:.6e} but --dx={args.dx:.6e}")
            return 2
    a = _leg_row("ax", args.ax_dir, args.t, args.dx, args.t_tol)
    b = _leg_row("3d", args.td_dir, args.t, args.dx, args.t_tol)
    if a is None or b is None:
        print(f"NO TEETH: pivot needs a finished sample at t={args.t:.6f} on both legs")
        return 2
    if abs(float(a["t_s"]) - float(b["t_s"])) > args.t_tol:
        print(f"NO TEETH: the two legs are sampled at t={a['t_s']} and t={b['t_s']}")
        return 2
    out = []
    out.append("ax  %s" % args.ax_dir)
    out.append("3d  %s" % args.td_dir)
    out.append("dx = %.4e m, t = %.3f s (matched mesh, no chord)" % (args.dx, args.t))
    out.append("")
    out.append("| quantity | ax | 3D | 3D-ax |")
    out.append("|---|---|---|---|")
    deltas = {}
    for name in ("TS_center", "TF_center", "TS_surface", "TF_surface", "X_pct"):
        va, vb = float(a[name]), float(b[name])
        deltas[name] = vb - va
        out.append("| %s | %.3f | %.3f | %+.3f |" % (name, va, vb, vb - va))
    out.append("")
    out.append("| criterion | reading | tolerance | verdict |")
    out.append("|---|---|---|---|")
    ts = abs(deltas["TS_center"])
    dx = abs(deltas["X_pct"])
    ok_ts = ts <= TOL_TS_CENTER
    ok_x = dx <= TOL_X_PP
    out.append("| C5 same-mesh dTS_center | %+.3f K (%.0f%% of tolerance) | %.1f K | %s |"
               % (deltas["TS_center"], 100.0 * ts / TOL_TS_CENTER, TOL_TS_CENTER,
                  "PASS" if ok_ts else "FAIL"))
    out.append("| C6 same-mesh dX | %+.3f pp (%.0f%% of tolerance) | %.1f pp | %s |"
               % (deltas["X_pct"], 100.0 * dx / TOL_X_PP, TOL_X_PP,
                  "PASS" if ok_x else "FAIL"))
    out.append("")
    out.append("")
    for line in PIVOT_SCOPE:
        out.append(line)
    out.append("")
    out.append("**%s**" % ("SAME-MESH PASS" if (ok_ts and ok_x) else "SAME-MESH FAIL"))
    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0 if (ok_ts and ok_x) else 1


EQX_TARGETS = (0.2, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0)
# Percent of conversion.  The sampler prints 10 significant digits, so a leg that lands
# exactly on a target can read 0.99999. Let it count: 1e-6 pp is six orders below the
# resolution anything in this battery is judged on.
EQX_X_TOL = 1.0e-6
EQX_KEYS = ("TS_center", "TF_center", "TS_surface", "TF_surface")


def _interp(rows, t_target):
    """Linear interpolation of one sampler series; None when t_target is outside its span."""
    if not rows:
        return None
    if t_target < rows[0][0] - 1.0e-9 or t_target > rows[-1][0] + 1.0e-9:
        return None
    prev = rows[0]
    for t, v in rows:
        if t >= t_target - 1.0e-12:
            span = t - prev[0]
            if span <= 1.0e-12:
                return v
            w = (t_target - prev[0]) / span
            w = min(1.0, max(0.0, w))
            return prev[1] + w * (v - prev[1])
        prev = (t, v)
    return rows[-1][1]


def _conversion_curve(run_dir):
    """[(t, X_pct)] for one leg, X measured against its own FIRST sample (the m0 rule).

    The running maximum keeps the curve monotone: a leg whose wood inventory wobbles by a
    few float32 ulp would otherwise report a conversion that goes backwards, and every
    clock lookup below interpolates on that curve.
    """
    wood = _rows(Path(run_dir) / "wood_S_global_integral.csv")
    if len(wood) < 2:
        print(f"NO TEETH: {run_dir} has no usable wood_S_global_integral.csv")
        return None
    mass0 = wood[0][1]
    if not (mass0 > 0.0):
        print(f"NO TEETH: {run_dir} starts at wood_S={mass0!r}, so X cannot be formed")
        return None
    out = []
    running = 0.0
    for t, mass in wood:
        running = max(running, 1.0 - mass / mass0)
        out.append((t, 100.0 * running))
    return out


def _t_at_x(curve, x_pct):
    """The clock at which this leg first reaches x_pct (interpolated); None if it never does."""
    if not curve or x_pct > curve[-1][1] + EQX_X_TOL:
        return None
    prev = curve[0]
    for t, x in curve:
        if x >= x_pct - EQX_X_TOL:
            span = x - prev[1]
            if span <= 1.0e-12:
                return t
            w = (x_pct - prev[1]) / span
            w = min(1.0, max(0.0, w))
            return prev[0] + w * (t - prev[0])
        prev = (t, x)
    return None


def equalx(args):
    """Compare two legs at MATCHED conversion: the ignition clock is removed, not sampled.

    A fixed-time table reads the two legs at different phases of the ignition pulse (3D runs
    9..24 s ahead), so a fixed-time delta mixes "different clock" with "different physics".
    Here each leg is interpolated onto a common X grid and the probes are compared at the
    matching clock, with the offset printed next to every row.

    It judges nothing: a matched-X offset at the CENTRE probe is not by itself a kinetics
    defect, because the two legs distribute the same global conversion over differently
    resolved fronts.  It is the evidence that rules a delta IN or OUT as a clock artifact.
    """
    banners = {}
    for label, run_dir in (("ax", args.ax_dir), ("3d", args.td_dir)):
        banner = _banner_dx(run_dir)
        if banner is None:
            print(f"NO TEETH: {label} leg has no 'dx=' sampler banner under {run_dir}")
            return 2
        banners[label] = banner
    curves = {}
    series = {}
    for label, run_dir in (("ax", args.ax_dir), ("3d", args.td_dir)):
        curve = _conversion_curve(run_dir)
        if curve is None:
            return 2
        curves[label] = curve
        series[label] = {name: _rows(Path(run_dir) / fname) for name, fname in SERIES}
    targets = EQX_TARGETS
    if args.x:
        targets = tuple(float(v) for v in args.x.split(",") if v.strip())

    out = []
    out.append("ax  %s  (dx=%.4e m)" % (args.ax_dir, banners["ax"]))
    out.append("3d  %s  (dx=%.4e m)" % (args.td_dir, banners["3d"]))
    if abs(banners["ax"] - banners["3d"]) > DX_REL_TOL * max(banners["ax"], banners["3d"]):
        out.append("NOTE: the two legs ran on DIFFERENT meshes -- the clock offset then also "
                   "absorbs the mesh error, so this table says nothing about format parity")
    out.append("")
    out.append("| X [%] | t_ax [s] | t_3D [s] | dt [s] | dTS_center | dTF_center | "
               "dTS_surface | dTF_surface |")
    out.append("|---|---|---|---|---|---|---|---|")
    compared = 0
    worst = None
    for x_pct in targets:
        ta = _t_at_x(curves["ax"], x_pct)
        tb = _t_at_x(curves["3d"], x_pct)
        if ta is None or tb is None:
            out.append("| %.2f | %s | %s | -- | -- | -- | -- | -- |"
                       % (x_pct,
                          "--" if ta is None else "%.1f" % ta,
                          "--" if tb is None else "%.1f" % tb))
            continue
        deltas = []
        for name in EQX_KEYS:
            va = _interp(series["ax"][name], ta)
            vb = _interp(series["3d"][name], tb)
            if va is None or vb is None:
                deltas.append(float("nan"))
            else:
                deltas.append(vb - va)
        compared += 1
        if abs(deltas[0]) == abs(deltas[0]):  # not NaN
            if worst is None or abs(deltas[0]) > abs(worst[0]):
                worst = (deltas[0], x_pct, tb - ta)
        out.append("| %.2f | %.1f | %.1f | %+.1f | %+.2f | %+.2f | %+.2f | %+.2f |"
                   % (x_pct, ta, tb, tb - ta, deltas[0], deltas[1], deltas[2], deltas[3]))
    if compared == 0:
        print("\n".join(out))
        print("NO TEETH: no target conversion was reached by BOTH legs")
        return 2
    out.append("")
    out.append("Matched-conversion rows compared: %d of %d targets" % (compared, len(targets)))
    if worst is not None:
        out.append("Widest matched-X centre offset: %+.2f K at X=%.2f %% (3D %+.1f s on the clock)"
                   % (worst[0], worst[1], worst[2]))
        out.append("Same-mesh fixed-time reading for comparison: see the pivot table.")
    text = "\n".join(out)
    print(text)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="3D pyrolysis acceptance battery (README 8.90)")
    sub = ap.add_subparsers(dest="mode", required=True)

    m = sub.add_parser("measure", help="read run directories and write the readings CSV")
    m.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR")
    m.add_argument("--t", type=float, default=150.0)
    m.add_argument("--t-tol", type=float, default=1.0e-6,
                   help="how far the latest sample may sit from --t (default: exact)")
    m.add_argument("--out", default="tests/docs/experiments/park6_3d_2026-11-01/"
                                   "lbm3d_acceptance_legs.csv")

    c = sub.add_parser("check", help="apply the criteria to the committed CSV")
    c.add_argument("--table", default="tests/docs/experiments/park6_3d_2026-11-01/"
                                      "lbm3d_acceptance_legs.csv")
    c.add_argument("--t-tol", type=float, default=1.0e-3,
                   help="allowed spread of the rows' sample times (default 1 ms)")

    rp = sub.add_parser("report", help="emit the markdown report of the committed CSV")
    rp.add_argument("--table", default="tests/docs/experiments/park6_3d_2026-11-01/"
                                       "lbm3d_acceptance_legs.csv")
    rp.add_argument("--t-tol", type=float, default=1.0e-3)
    rp.add_argument("--out", default=None, help="default: print to stdout")

    f = sub.add_parser("finalize", help="seam-check every leg, rewrite the table, judge it")
    f.add_argument("--battery", choices=sorted(BATTERIES), default="t783",
                   help="t783 = the four canonical legs of README 8.90 (default); "
                        "t879 = the 879 K recheck battery of audit 5.1")
    f.add_argument("--leg", action="append", default=[], metavar="LABEL=DIR",
                   help="override the battery's leg list")
    f.add_argument("--t", type=float, default=150.0)
    f.add_argument("--t-tol", type=float, default=1.0e-6)
    f.add_argument("--out", default=None,
                   help="default: the table belonging to --battery")

    pv = sub.add_parser("pivot", help="compare ax and 3D on the SAME dx (no chord)")
    pv.add_argument("--ax-dir", required=True, help="the <case> dir holding the ax CSVs")
    pv.add_argument("--td-dir", required=True, help="the <case> dir holding the 3D CSVs")
    pv.add_argument("--dx", type=float, required=True, help="the dx BOTH legs ran on [m]")
    pv.add_argument("--t", type=float, default=150.0)
    pv.add_argument("--t-tol", type=float, default=1.0e-6)
    pv.add_argument("--out", default=None, help="also write the table here")

    ex = sub.add_parser("equalx", help="compare two legs at MATCHED conversion (clock removed)")
    ex.add_argument("--ax-dir", required=True, help="the <case> dir holding the ax CSVs")
    ex.add_argument("--td-dir", required=True, help="the <case> dir holding the 3D CSVs")
    ex.add_argument("--x", default=None,
                    help="comma-separated conversions in percent (default: %s)"
                         % ",".join("%g" % v for v in EQX_TARGETS))
    ex.add_argument("--out", default=None, help="also write the table here")

    args = ap.parse_args(argv)
    if args.mode == "measure":
        return measure(args)
    if args.mode == "check":
        return check(args)
    if args.mode == "report":
        return report(args)
    if args.mode == "pivot":
        return pivot(args)
    if args.mode == "equalx":
        return equalx(args)
    return finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())

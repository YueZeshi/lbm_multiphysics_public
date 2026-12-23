"""Where the solid temperature conductor lives in each format (L23 implementation scope).

Role:
    Census the three sites that decide how solid enthalpy moves between cells -- the shared
    conductivity/capacity numerator, the per-cell lattice diffusivity that the scalar kernel
    relaxes with, and whether a face-flux (conservative) channel exists at all.  Audit 5.49
    proved the leak is the *form* of the operator (D per cell, capacity only in D), so the
    fix has to be a face-flux path; this script says which formats have one today.

Callers:
    scripts only; tests/core/test_solid_conduction_scope.py pins its finding (3D has none),
    so the gate flips the day a 3D face-flux channel lands.

Why a census instead of a grep: the leak is fixed by ONE of these sites changing shape, and
the audit needs a machine-checkable statement of the starting point.  Printing the counts
also means an empty scan cannot pass as "nothing to do" (R62).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

SITES = (
    dict(
        key="solid_k_over_c",
        role="shared k/C numerator (derived diffusivity)",
        path="src/LBM/common/_thermal_base.py",
        needle="def solid_diff_coefficient(ts, i):",
        fmt="common",
    ),
    dict(
        key="d3q7_per_cell_tau",
        role="per-cell tau = 4*D(i)+0.5 -- the temperature-form operator",
        path="src/LBM/LBM3D/_scalarField.py",
        needle="return 4 * self.diff_coefficient(i) + 0.5",
        fmt="3d",
    ),
    dict(
        key="3d_ts_relaxation",
        role="3D solid collision site that consumes that tau",
        path="src/LBM/LBM3D/_evolution.py",
        needle="ts_omega = 1.0 / self.TS.tau(i)",
        fmt="3d",
    ),
    dict(
        key="ax_face_flux_ts",
        role="ax radial face flux for TS (conservative channel, radial links only)",
        path="src/LBM/LBM_ax/_step_sources.py",
        needle="def _substep_face_flux_TS(self, i, j):",
        fmt="ax",
    ),
    dict(
        key="ax_arming_gate",
        role="why park6 gets no substep coverage: the host cannot evaluate d_lu",
        path="src/LBM/LBM_ax/_io.py",
        needle="no d_lu is known and no radial-FV",
        fmt="ax",
    ),
)

FACE_FLUX_TOKENS = ("_substep_face_flux",)   # the substep face-flux solver, not the solid>=1 mail


def scan(repo: Path = REPO):
    """Return one row per site: does the needle appear, and on which line."""
    rows = []
    for site in SITES:
        path = repo / site["path"]
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
        line = 0
        for n, raw in enumerate(text.splitlines(), start=1):
            if site["needle"] in raw:
                line = n
                break
        rows.append(dict(site, line=line, found=bool(line), exists=path.is_file()))
    return rows


def face_flux_channels(repo: Path = REPO):
    """Format -> list of files that carry any face-flux symbol (the conservative path)."""
    out = {}
    for fmt, root in (("2d", "src/LBM/LBM2D"), ("3d", "src/LBM/LBM3D"), ("ax", "src/LBM/LBM_ax")):
        hits = []
        for path in sorted((repo / root).glob("*.py")):
            text = path.read_text(encoding="utf-8")
            if any(tok in text for tok in FACE_FLUX_TOKENS):
                hits.append(path.name)
        out[fmt] = hits
    return out


def format_report(rows, channels):
    """Human table plus the verdict the gate pins."""
    lines = []
    lines.append("site                              fmt      line  status")
    lines.append("-" * 72)
    for row in rows:
        status = "found" if row["found"] else ("MISSING" if row["exists"] else "no file")
        lines.append(
            f"{row['key']:<33} {row['fmt']:<8} {row['line']:>4}  {status}"
        )
    lines.append("")
    for fmt, hits in channels.items():
        lines.append(f"face-flux files [{fmt}]: {hits if hits else 'none'}")
    lines.append("")
    have_3d = bool(channels.get("3d"))
    lines.append(
        "VERDICT: 3D " + ("HAS" if have_3d else "has NO")
        + " conservative face-flux channel for TS;"
    )
    lines.append(
        "         ax has one (radial links only) but park6 cannot arm it"
        " -- audit 5.12/5.52."
    )
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=str(REPO), help="repository root (default: this one)")
    args = parser.parse_args(argv)
    repo = Path(args.repo)
    rows = scan(repo)
    channels = face_flux_channels(repo)
    if not any(row["exists"] for row in rows):
        print(f"NO TEETH: none of the {len(SITES)} census files exist under {repo}")
        return 2
    for line in format_report(rows, channels):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())

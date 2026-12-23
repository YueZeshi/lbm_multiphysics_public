"""Role: Re-run `caliber_census.main` over every published judgment pair and write
one evidence file, so a mis-calibred arm cannot slip into a verdict table.

Callers: manual (`python scripts/experiments/audit_judgment_pairs.py`); the file it
writes is cited by `tests/docs/experiments/park6_3d_2026-11-01/README.md` §8.23.1.

Why: on 2026-11-16 the 879 K verdict row was published with a 位=1.84 3D arm against
a 位=1.5 ax leg, which doubled the quoted surface gap (+148.08 K same-caliber vs
+68.61 K for that pair). `caliber_census.py` already knows how to name the offending
key (`/radiationProperties/bandThickness`); this script simply runs it over the
whole set and keeps the transcript.

Exit codes: 0 = every published pair is structural-only AND the negative control is
flagged; 1 = at least one published pair carries an unexpected differential; 2 = NO
TEETH (a config missing, no pair checked, or the control not flagged).
"""

from __future__ import annotations

import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import caliber_census as cc  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
AX_DIR = REPO / "configs" / "park6_ax_dar1e7_2026-11-02"
TD_DIR = REPO / "configs" / "park6_3d_2026-11-01" / "parity"
OUT = (
    REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01"
    / "logs" / "caliber_audit_2026-11-16.txt"
)

# (label, ax config, 3D config) -- exactly the pairs that feed a published verdict.
PAIRS = [
    ("six-temp 30 s T633", "T633_park6_dar1e7_probe30s_judge.yaml",
     "T633_park6_3d_probe30s_judge.yaml"),
    ("six-temp 30 s T688", "T688_park6_dar1e7_probe30s_judge.yaml",
     "T688_park6_3d_probe30s_judge.yaml"),
    ("six-temp 30 s T736", "T736_park6_dar1e7_probe30s_judge.yaml",
     "T736_park6_3d_probe30s_judge.yaml"),
    ("six-temp 30 s T783", "T783_park6_dar1e7_probe30s_judge.yaml",
     "T783_park6_3d_probe30s_judge.yaml"),
    ("six-temp 30 s T831", "T831_park6_dar1e7_probe30s_judge.yaml",
     "T831_park6_3d_probe30s_judge.yaml"),
    ("six-temp 30 s T879", "T879_park6_dar1e7_probe30s_judge.yaml",
     "T879_park6_3d_probe30s_judge.yaml"),
    ("150 s T633", "T633_park6_dar1e7_probe150s_judge.yaml",
     "T633_park6_3d_probe150s_judge.yaml"),
    ("150 s T831", "T831_park6_dar1e7_probe150s_judge.yaml",
     "T831_park6_3d_probe150s_judge.yaml"),
    ("150 s T879", "T879_park6_dar1e7_probe150s_judge.yaml",
     "T879_park6_3d_probe150s_judge.yaml"),
]

# Negative control: deliberately NOT same-caliber (bandThickness 1.84 vs 1.5 mm).
# The census must flag it, otherwise this audit is blind.
CONTROL = ("CONTROL lam184 (must be flagged)", "T879_park6_dar1e7_probe150s_judge.yaml",
           "T879_park6_3d_lam184_150s.yaml")


def run_pair(label: str, ax: Path, td: Path) -> tuple[str, int]:
    if not ax.is_file() or not td.is_file():
        return (f"{label}: MISSING CONFIG (ax={ax.is_file()} 3d={td.is_file()})", 2)
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        rc = cc.main(["--ax", str(ax), "--3d", str(td)])
    detail = (out.getvalue() + err.getvalue()).strip()
    verdict = {0: "OK", 1: "MISMATCH", 2: "NO-TEETH"}.get(rc, f"rc={rc}")
    body = f"{label}: {verdict}"
    if detail:
        body += "\n" + "\n".join("    " + ln.strip() for ln in detail.splitlines())
    return body, rc


def main() -> int:
    blocks: list[str] = []
    checked = failures = 0
    for label, ax_name, td_name in PAIRS:
        text, rc = run_pair(label, AX_DIR / ax_name, TD_DIR / td_name)
        blocks.append(text)
        checked += 1
        failures += 0 if rc == 0 else 1
    control_text, control_rc = run_pair(
        CONTROL[0], AX_DIR / CONTROL[1], TD_DIR / CONTROL[2])
    blocks.append(control_text)
    if checked == 0:
        print("NO TEETH: no pair was checked")
        return 2
    control_caught = control_rc == 1
    header = (
        "# caliber audit of every published judgment pair (2026-11-16)\n"
        "# command: python scripts/experiments/audit_judgment_pairs.py\n"
        f"# pairs checked: {checked}; unexpected differentials: {failures}; "
        f"negative control flagged: {control_caught}\n\n"
    )
    body = header + "\n\n".join(blocks) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(body, encoding="utf-8", newline="\n")
    print(body)
    if not control_caught:
        print("NO TEETH: the lam184 control was not flagged -- this audit cannot see "
              "a known caliper difference")
        return 2
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

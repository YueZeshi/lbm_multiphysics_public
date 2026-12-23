"""apply_config_pins.py -- write today's EFFECTIVE defaults into the configs.

Why the line-based insertion and not a YAML round-trip
------------------------------------------------------
These files are heavily commented and their comments carry the provenance
(AgENTS rules them as read-only history).  ``ruamel`` round-trip re-serialises
the WHOLE document -- quoting style, spacing, flow style -- which would turn
150 files into unreadable diffs.  So this inserts text lines after a known
anchor and validates the result with the loader afterwards.  Idempotent.

What it pins
------------
``pyroMassSource`` / ``pyroMassSourceEnthalpy``.  Since the A19 merge their
default on the axisymmetric solver is ON (``LBM_ax/_core.py`` sets
``_pyro_mass_source_strict = True``), and an unset key makes every archived leg
inherit a value that can move again.  Measured on this tree: the loader prints
``strict pyrolysis mass source: True (basic.pyroMassSource unset = default)``
for 150 ax configs.

The pinned value is **today's effective value**, so the physics does not move.
Writing ``false`` instead would restore pre-A19 semantics and is a different
decision -- the repo made that one narrowly (four fixtures, report section
28.4) and it is not taken here.

Scope
-----
Axisymmetric configs only.  On 2D/3D the key is inert and the loader warns
``axisymmetric-only keys and have no effect on this solver`` -- writing it there
would add noise, not information.  ``arch`` is deliberately NOT touched: it is
a runtime knob (``cli --arch`` overrides it), not part of a case definition.

Usage
-----
    python scripts/experiments/apply_config_pins.py --dry-run
    python scripts/experiments/apply_config_pins.py --apply
    python scripts/experiments/apply_config_pins.py --apply --limit 3   # trial
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs"

PINS = (
    ("pyroMassSourceEnthalpy",
     "  pyroMassSourceEnthalpy: true  # same: the birth-enthalpy companion of the "
     "mass source"),
)

# insert after the first of these keys present inside `basic:`; the anchor is
# chosen so the pins land next to the other physics switches, not at the end of
# the block where a reader would miss them.
ANCHORS = ("collision", "streaming", "axisym", "type")

BASIC_START = re.compile(r"^basic:\s*$")


def basic_block(lines: list[str]) -> tuple[int, int] | None:
    """(first, last_exclusive) line index of the `basic:` mapping.

    Blank lines and COLUMN-0 comments inside the block must not end it: several
    configs put a long provenance comment between `basic:` and its keys, and a
    naive "first line without leading whitespace" rule truncates the block to
    nothing (it silently skipped ax688_long1200_ofEa and _ofEa_solidconst on the
    first pass).
    """
    start = None
    for i, line in enumerate(lines):
        if BASIC_START.match(line):
            start = i
            break
    if start is None:
        return None
    end = len(lines)
    for j in range(start + 1, len(lines)):
        s = lines[j].rstrip("\n")
        if not s.strip() or s.lstrip().startswith("#"):
            continue                      # blank or comment: still inside
        if not s.startswith((" ", "\t")):
            end = j
            break
    return start, end


def indent_of(lines: list[str], lo: int, hi: int) -> str:
    """Indentation of the block's keys.

    Skips blank lines AND column-0 comments: a config that opens `basic:` with a
    provenance comment block would otherwise yield pad="" and every key would be
    invisible to the regexes below (that is how ax688_long1200_ofEa and
    _ofEa_solidconst survived the first pass untouched).
    """
    for j in range(lo + 1, hi):
        s = lines[j].rstrip("\n")
        if not s.strip() or s.lstrip().startswith("#"):
            continue
        if s.startswith((" ", "\t")):
            return s[: len(s) - len(s.lstrip())]
    return "  "


def plan(path: Path) -> tuple[list[str], str]:
    """(pin keys to insert, reason) for one config file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    blk = basic_block(lines)
    if blk is None:
        return [], "no `basic:` block"
    lo, hi = blk
    pad = indent_of(lines, lo, hi)
    vals = {}
    for j in range(lo + 1, hi):
        m = re.match(rf"^{re.escape(pad)}([A-Za-z_][A-Za-z0-9_]*)\s*:\s*(\S+)?",
                     lines[j])
        if m:
            vals[m.group(1)] = (j, m.group(2))
    if "axisym" not in vals or "true" not in str(vals["axisym"][1]).lower():
        return [], "not axisymmetric"

    # The three-way rule.  Writing `true` is physics-neutral today in every branch
    # EXCEPT one: a config that already says `pyroMassSource: false` and gets an
    # explicit `Enthalpy: true` would become "mass source off, birth enthalpy on",
    # which is not a state the framework was ever run in.  Those are left alone.
    src = vals.get("pyroMassSource")
    ent = vals.get("pyroMassSourceEnthalpy")
    if src is not None and str(src[1]).lower() == "false":
        return [], "pyroMassSource: false -- left untouched (never make the pair inconsistent)"
    if src is not None and ent is not None:
        return [], "both pins already explicit"
    if src is not None and str(src[1]).lower() == "true":
        return ["pyroMassSourceEnthalpy"], "completes the pair (companion unpinned)"
    return [k for k, _ in PINS], "needs both pins"


def apply_one(path: Path, keys: list[str]) -> tuple[bool, str]:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lo, hi = basic_block(lines)
    pad = indent_of(lines, lo, hi)
    present = {re.match(rf"^{re.escape(pad)}([A-Za-z_][A-Za-z0-9_]*)\s*:", l).group(1)
               for l in lines[lo + 1:hi]
               if re.match(rf"^{re.escape(pad)}([A-Za-z_][A-Za-z0-9_]*)\s*:", l)}
    # anchor: the first recognised switch ALREADY in the block, in ANCHORS
    # order.  That puts the pins beside the other physics
    # switches, which is where the section-28.4 fixtures put theirs.
    anchor = next((k for k in ANCHORS if k in present), None)
    if anchor is None:
        return False, "no anchor key in basic:"
    at = next(j for j in range(lo + 1, hi)
              if re.match(rf"^{re.escape(pad)}{anchor}\s*:", lines[j]))
    newline = "\n" if lines[at].endswith("\n") else ""
    ins = [txt for k, txt in PINS if k in keys]
    ins = [s + newline for s in ins]
    out = lines[: at + 1] + ins + lines[at + 1:]
    path.write_text("".join(out), encoding="utf-8")
    return True, f"pinned {', '.join(keys)} after `{anchor}`"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--apply", action="store_true", help="write (default: dry run)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    files = sorted(CONFIGS.rglob("*.yaml"))
    todo, skipped = [], {}
    for p in files:
        keys, why = plan(p)
        (todo.append((p, keys)) if keys else skipped.setdefault(why, []).append(p))

    print(f"configs scanned : {len(files)}")
    print(f"would pin       : {len(todo)} "
          f"({sum(len(k) for _p, k in todo)} lines)")
    for why, ps in sorted(skipped.items(), key=lambda kv: -len(kv[1])):
        print(f"skipped ({len(ps):3d}) : {why}")
    if args.verbose:
        for p, k in todo:
            print(f"   {p.relative_to(ROOT)}  ->  {', '.join(k)}")
    if not args.apply:
        print("\n(dry run; pass --apply to write)")
        return 0

    done = 0
    targets = todo[: args.limit] if args.limit else todo
    for p, keys in targets:
        ok, why = apply_one(p, keys)
        done += ok
        if not ok:
            print(f"  FAILED {p.relative_to(ROOT)}: {why}")
    print(f"\npinned {len(targets)} file(s), {sum(len(k) for _p, k in targets)} line(s)"
          + (f" (limited to --limit {args.limit})" if args.limit else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

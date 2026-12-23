"""Build the 879 K emissivity-UDF legs from existing 300 s legs .

Role:
    Text surgery (AGENTS R50): take a known leg verbatim and change only the
    emissivity entry, so the only physical difference is "constant eps = 0.6 ->
    Park Eq.15 ramp eps(T) = 0.7 + 0.22*min(max((T-450)/100,0),1)".
Callers: none (command-line generator); the legs it writes are run by
    ``ax_emudf_879_runner.py``.

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_emudf_879_leg_maker.py [--check]
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
OUTDIR = REPO / "benchmarks/park3_ax/emudf_879_2026-10-22"

EPS_UDF = 'emissivityUdf: "0.7 + 0.22*min(max((T-450)/100,0),1)"'
EPS_UDF_COMMENT = (
    "# Park Table 7 + Eq.15: eps 0.7 (Ts<450 K) -> 0.92 (Ts>550 K); replaces the\n"
    "      # unsourced constant 0.6 of the base leg (A/B 2026-10-22).\n      "
)

# tag, source leg, source name suffix, endTime
LEGS = [
    ("dh6e10_emudf", "benchmarks/park3_ax/darcy6e10_879_2026-10-22/ax_T879_dh6e10.yaml",
     "ax_T879_dh6e10_emudf", 300.0),
    ("dc2p5e6_emudf", "benchmarks/park3_ax/tscan_u01_2026-10-22/ax_T879_u01.yaml",
     "ax_T879_dc2p5e6_emudf", 300.0),
    # the 2x2 quadrant completion: physically-consistent alpha AND eps(T) ramp
    ("dh6e10_sdderived_emudf",
     "benchmarks/park3_ax/darcy6e10_879_2026-10-22/ax_T879_dh6e10_sdderived.yaml",
     "ax_T879_dh6e10_sdderived_emudf", 300.0),
]


def replace_once(text: str, old: str, new: str, what: str) -> str:
    count = text.count(old)
    if count != 1:
        raise SystemExit(f"{what}: expected exactly 1 occurrence, found {count}")
    return text.replace(old, new)


def build(tag: str, src_rel: str, new_name: str, end_time: float, check: bool) -> str:
    src = REPO / src_rel
    text = src.read_text(encoding="utf-8")
    lines = text.splitlines(keepends=True)

    # 1. emissivity: constant -> Park Eq.15 ramp (the only physical change)
    out: list[str] = []
    hit = 0
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("emissivity:") and "Udf" not in stripped:
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}{EPS_UDF_COMMENT}{EPS_UDF}\n")
            hit += 1
            continue
        out.append(line)
    if hit != 1:
        raise SystemExit(f"{tag}: expected 1 'emissivity:' line, found {hit}")
    text = "".join(out)

    # 2. identity: name + the four output dirs get the tag suffix
    src_name = None
    for line in text.splitlines():
        if line.strip().startswith("name:"):
            src_name = line.split("name:", 1)[1].strip()
            break
    if not src_name:
        raise SystemExit(f"{tag}: no basic.name found")
    text = replace_once(text, f"name: {src_name}", f"name: {new_name}", f"{tag} name")
    text = text.replace(src_name, new_name)  # legacy run-name occurrences (comments harmless)

    # Output paths carry a *different* stem than basic.name on these legs
    # (e.g. runs/sampling_axT879_u01_sens_dh6e10).  A name-only rename therefore
    # made every UDF leg write into its parent's directory -- with clear:true that
    # wiped the parent's sampling data on the first aborted run.  Suffix the stem.
    rewrites = (
        (re.compile(r"^(\s*)path: runs/vtk_\S+$", re.M), r"\1path: runs/vtk_" + new_name),
        (re.compile(r"^(\s*)path: runs/ckpt_\S+$", re.M), r"\1path: runs/ckpt_" + new_name),
        (re.compile(r"^(\s*)path: runs/snap_\S+$", re.M), r"\1path: runs/snap_" + new_name + ".yaml"),
        (re.compile(r"^(\s*)output_dir: runs/sampling_\S+$", re.M),
         r"\1output_dir: runs/sampling_" + new_name),
    )
    for pattern, repl in rewrites:
        text, n = pattern.subn(repl, text)
        if n != 1:
            raise SystemExit(f"{tag}: expected exactly 1 {pattern.pattern!r} line, rewrote {n}")
    # 3. endTime: rewrite whatever value the source leg carries
    out = []
    hit = 0
    for line in text.splitlines(keepends=True):
        if line.strip().startswith("endTime:"):
            indent = line[: len(line) - len(line.lstrip())]
            out.append(f"{indent}endTime: {end_time:g}\n")
            hit += 1
            continue
        out.append(line)
    if hit != 1:
        raise SystemExit(f"{tag}: expected 1 'endTime:' line, found {hit}")
    text = "".join(out)
    if not check:
        OUTDIR.mkdir(parents=True, exist_ok=True)
        (OUTDIR / f"ax_T879_{tag}.yaml").write_text(text, encoding="utf-8", newline="\n")
    return f"{tag}: name={new_name} endTime={end_time:g} bytes={len(text)}"


def main(argv: list[str]) -> int:
    check = "--check" in argv
    for tag, src_rel, new_name, end_time in LEGS:
        print(build(tag, src_rel, new_name, end_time, check))
    print("OK" if not check else "check OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

r"""T10 633 K grid/extension campaign: derive configs by text surgery (R50).

Base: configs/sup_2026-11-04/e1b_633.yaml (arch cuda, DX 1 mm, DT 2.5 ms).
Only the旋钮 listed in CASES are touched; all physics stays byte-identical.
"""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
BASE = ROOT / "configs" / "sup_2026-11-04" / "e1b_633.yaml"
OUT = ROOT / "configs" / "t10_2026-12-01"

# name -> (DX, DT, endTime, checkpoint_interval_s)
CASES = {
    # thermal/step-speed probe (2D axisym, 1 mm baseline physics)
    "probe_dx10_5s":        (0.001,  0.0025,   5.0,  2.0),
    # extension of the reported 1 mm leg to terminal state
    "ext_dx10":             (0.001,  0.0025, 3000.0, 5.0),
    # 0.8 mm coupled refinement, extended
    "ext_dx08":             (0.0008, 0.0016, 3000.0, 5.0),
    # time-step-only refinement at fixed 1 mm space step
    "sep_dx10_dt125":       (0.001,  0.00125, 3000.0, 5.0),
    # finer grid; shorter reach first (16x cost of 1 mm)
    "fine_dx05":            (0.0005, 0.000625, 1200.0, 5.0),
}


def derive(text: str, name: str, dx: float, dt: float, end: float, ck: float) -> str:
    lines = text.splitlines(keepends=True)
    in_out = in_samp = False
    out = []
    for ln in lines:
        s = ln.strip()
        if s == "outputControl:":
            in_out, in_samp = True, False
        elif s == "sampling:":
            in_out, in_samp = False, True
        elif s and not s.startswith("#") and not s.startswith("-") and not ln.startswith((" ", "\t")):
            in_out = in_samp = False
        if s.startswith("name: ") and len(ln) - len(ln.lstrip()) == 2 and not in_out and not in_samp:
            # only basic.name has 2-space indentation; sampling entries use 4 spaces
            ln = ln.replace("e1b_633", name)
        elif s.startswith("DX: "):
            ln = ln.replace("0.001", repr(dx) if dx != 0.001 else "0.001")
        elif s.startswith("endTime: "):
            ln = f"  endTime: {end!r}\n"
        elif s.startswith("DT: "):
            ln = f"  DT: {dt!r}\n"
        elif in_out and s.startswith("interval: ") and len(ln) - len(ln.lstrip()) == 4:
            # only the checkpoint block uses a 4-space interval (vtk/log/snapshot are also 4);
            # distinguish by the preceding block marker tracked below
            pass
        out.append(ln)
    text = "".join(out)

    # targeted surgery inside outputControl: checkpoint.interval and all three paths
    lines = text.splitlines(keepends=True)
    block = None
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s in ("vtk:", "checkpoint:", "log:", "snapshot:"):
            block = s[:-1]
        if block == "checkpoint" and s.startswith("interval: "):
            lines[i] = "    interval: " + repr(ck) + "\n"
        if block and s.startswith("path: ") and block != "log":
            lines[i] = f"    path: runs/t10_2026-12-01/{block}_{name}\n"
    text = "".join(lines)
    text = text.replace("output_dir: runs/sup_2026-11-04/e1b_633",
                        f"output_dir: runs/t10_2026-12-01/{name}")
    return text


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", help="case name; omit for all")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    names = args.case or (list(CASES) if args.all else [])
    if not names:
        ap.error("pass --case NAME or --all")
    OUT.mkdir(parents=True, exist_ok=True)
    base = BASE.read_text(encoding="utf-8")
    for name in names:
        if name not in CASES:
            raise SystemExit(f"unknown case {name}")
        dx, dt, end, ck = CASES[name]
        target = OUT / f"{name}.yaml"
        target.write_text(derive(base, name, dx, dt, end, ck), encoding="utf-8", newline="\n")
        print(f"wrote {target.relative_to(ROOT)}  DX={dx} DT={dt} end={end} ckpt={ck}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

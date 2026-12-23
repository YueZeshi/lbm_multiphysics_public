"""Grid/time-step refinement legs at 879 K (from the `final_u01` leg).

Role:
    Produces the two legs needed to separate temporal from spatial error:
      temporal-only : DX unchanged (1e-3), DT 5e-3 -> 2.5e-3
      spatial+fine  : DX 1e-3 -> 5e-4, DT 5e-3 -> 2.5e-3
    Everything else (physics, chemistry, BC, radiation, sampling probes) is byte
    identical to `ax_T879_final_u01.yaml`; only `spaceControl.DX`,
    `timeControl.DT`, `basic.name` and the four output paths differ, and each of
    those substitutions is asserted to hit exactly once (R50 text surgery).
Callers: operator (2026-10-22 "check grid convergence").

Usage:
    .venv/Scripts/python.exe scripts/experiments/ax_gridconv_879_leg_maker.py
    .venv/Scripts/python.exe scripts/experiments/ax_gridconv_879_leg_maker.py --check
"""

from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "benchmarks/park3_ax/final_u01_2026-10-22/ax_T879_final_u01.yaml"
OUT = REPO / "benchmarks/park3_ax/gridconv_879_2026-10-22"

# tag -> (DX, DT, cells comment)
LEGS = {
    "dx1e3_dt2p5e3": ("0.001", "2.5e-3"),
    # DEAD ARM (2026-10-22): DX halved at fixed DT drives the gas diffusion number
    # d_lu = D*DT/DX^2 from 0.5 to ~2.0 and the leg diverges by step 20000
    # (rho -> 1e-12 floor, v NaN).  Kept for the record, do not read its numbers.
    "dx5e4_dt2p5e3": ("5.0e-4", "2.5e-3"),
    # the usable spatial arm: DT scaled with DX^2 so d_lu stays at the production 0.5
    "dx5e4_dt6p25e4": ("5.0e-4", "6.25e-4"),
}


def replace_once(text: str, old: str, new: str) -> str:
    hits = text.count(old)
    if hits != 1:
        raise SystemExit(f"expected exactly one hit, got {hits}: {old!r}")
    return text.replace(old, new)


def build(tag: str, dx: str, dt: str, base: str) -> str:
    text = base
    dx_cells = round(0.053 / float(dx)), round(0.300 / float(dx))
    text = replace_once(
        text,
        "  DX: 0.001                   # 53 x 300 = 15900 cells (preflight 口径)",
        f"  DX: {dx:<22s} # {dx_cells[0]} x {dx_cells[1]} = "
        f"{dx_cells[0] * dx_cells[1]} cells (preflight 口径)",
    )
    text = replace_once(text, "  DT: 5.0e-3", f"  DT: {dt}")
    name_old = "  name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_final_u01_T879"
    text = replace_once(text, name_old, f"  name: park_macro_ax_m3_T879_gridconv_{tag}")
    for key, suffix in (("vtk", "vtk"), ("ckpt", "ckpt"), ("snap", "snap")):
        text = replace_once(
            text,
            f"    path: runs/{suffix}_axT879_final_u01",
            f"    path: runs/{suffix}_axT879_gridconv_{tag}",
        )
    text = replace_once(
        text,
        "  output_dir: runs/sampling_axT879_final_u01",
        f"  output_dir: runs/sampling_axT879_gridconv_{tag}",
    )
    # the source line claims 100 000 steps at DT=5e-3; keep the comment honest
    text = replace_once(
        text,
        "#     6.0 R，按「>=5R」判据取的余量；本腿不再有余量口径，直接对齐基准几何）",
        "#     6.0 R，按「>=5R」判据取的余量；本腿不再有余量口径，直接对齐基准几何）\n"
        f"# [gridconv-{tag}] DX={dx} DT={dt}：只改网格/步长，物理与边界逐字同 final_u01。",
    )
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the legs on disk, do not write")
    args = ap.parse_args()

    base = SRC.read_text(encoding="utf-8")
    if "  DX: 0.001" not in base or "  DT: 5.0e-3" not in base:
        raise SystemExit(f"unexpected source layout in {SRC.as_posix()}")

    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for tag, (dx, dt) in LEGS.items():
        text = build(tag, dx, dt, base)
        path = OUT / f"ax_T879_gridconv_{tag}.yaml"
        if args.check:
            if not path.exists():
                print(f"MISSING {path.name}")
                bad += 1
                continue
            have = path.read_text(encoding="utf-8")
            ok = (have == text)
            print(f"{'OK  ' if ok else 'DIFF'} {path.name}"
                  f"  DX={dx} DT={dt} lines={len(have.splitlines())}")
            bad += 0 if ok else 1
            continue
        path.write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {path.relative_to(REPO)}  DX={dx} DT={dt} lines={len(text.splitlines())}")

    if not args.check:
        for tag, (dx, dt) in LEGS.items():
            print(f"{tag:16s} DX={dx:8s} DT={dt:8s} cells={round(0.053 / float(dx))}x"
                  f"{round(0.300 / float(dx))} steps={round(500 / float(dt))}")
        return 0

    if bad:
        print(f"{bad} leg(s) not OK")
        return 1
    print(f"all {len(LEGS)} leg(s) OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

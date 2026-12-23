"""Role: Generate the 3x3 exchange-coefficient x viscosity sweep on the T736 leg.

Callers: manual (``python scripts/experiments/create_ax_T736_transfer_visc_sweep.py``);
the legs are then run by ``scripts/experiments/run_ax_T736_darcy_case.py`` and plotted
by ``scripts/experiments/plot_ax_T736_transfer_visc_sweep.py``.

Design (user request m02290: "传热系数和粘性也会较大的影响 ... 扫一下这两个参数对热解
过程中心温度的影响"):

* base = ``benchmarks/park3_ax/ax_T736_park3.yaml`` (the leg that completes 800 s at
  79.08 %, ``porousModel: darcy`` + 2.5e6, ``exchangeCoef: 2.0``,
  Sutherland ``As: 1.3376e-06`` / ``Ts: 170.0``).  ``test1`` is NOT usable as a base:
  its ``darcy-high`` 6e10 lane diverges at t ~ 148 s (report §8).
* factor A = ``initialCondition.solid.exchangeCoef`` [W/(m^2 K)] at 0.2 / 2 / 20 x
  (x10 each way); with ``exchangeSurface: 1e5`` [m^2/m^3] the product that the kernel
  actually uses is ``h_sav = exchangeCoef * exchangeSurface`` [W/(m^3 K)].
* factor B = viscosity, scaled by multiplying the Sutherland ``As`` (mu is linear in
  ``As``): x0.25 / x1 / x4  =>  mu(736 K) = 7.4e-6 / 2.95e-5 / 1.18e-4 Pa s.
* the (2.0, x1) corner is the base config itself; it is regenerated like every other
  cell (identical content apart from name and output paths).  It MUST NOT reuse
  ``runs/benchmarks/park3_ax/ax_T736_park3_v1``: that leg was written 19:23 on, three hours BEFORE the solid-thermal refactor rewrote the base yaml at
  22:16 (``thermalPropertiesSolid.solidCp/solidCond`` -> per-species ``thermal``,
  wood cp/k 2400/0.25 -> 1800/0.341, char 1500/0.20 -> 1054/0.156), so the archived
  corner belongs to a different property set than the other fourteen cells.

Text surgery only (AGENTS R50: no YAML round-trip).  Every replacement asserts its hit
count so a silently-missed edit cannot produce a leg that is not what its name says.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/park3_ax/ax_T736_park3.yaml"
OUT_DIR = ROOT / "benchmarks/park3_ax/transfer_visc_sweep"
RUN_ROOT = "runs/benchmarks/park3_ax/transfer_visc_sweep"
BASE_RUN = "runs/benchmarks/park3_ax/ax_T736_park3_v1/"

H_LEVELS = (0.2, 2.0, 20.0)
MU_SCALES = (0.5, 1.0, 2.0)
BASE_H = 2.0
BASE_AS = 1.3376e-06
BASE_NAME = "  name: ax_T736_park3\n"


def tag(h: float, s: float) -> str:
    """Filesystem-safe leg tag, e.g. h0.2_mu0.25."""
    def fmt(x: float) -> str:
        text = f"{x:g}".replace(".", "p")
        return text

    return f"h{fmt(h)}_mu{fmt(s)}"


def build(h: float, s: float) -> Path:
    text = BASE.read_text(encoding="utf-8")
    if text.count(BASE_NAME) != 1:
        raise RuntimeError(f"anchor {BASE_NAME!r} hit {text.count(BASE_NAME)} times")
    if text.count("      exchangeCoef: 2.0\n") != 1:
        raise RuntimeError("exchangeCoef anchor is not unique")
    if text.count(f"    As: {BASE_AS}\n") != 1:
        raise RuntimeError("Sutherland As anchor is not unique")
    if text.count(BASE_RUN) != 4:
        raise RuntimeError(f"output anchor hit {text.count(BASE_RUN)} times, expected 4")

    name = tag(h, s)
    text = text.replace(BASE_NAME, f"  name: ax_T736_{name}\n")
    text = text.replace("      exchangeCoef: 2.0\n", f"      exchangeCoef: {h:g}\n")
    text = text.replace(f"    As: {BASE_AS}\n", f"    As: {BASE_AS * s:.6e}\n")
    text = text.replace(BASE_RUN, f"{RUN_ROOT}/{name}/")
    path = OUT_DIR / f"ax_T736_{name}.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    made = []
    for h in H_LEVELS:
        for s in MU_SCALES:
            made.append(build(h, s))
    for p in made:
        print(f"  {p.relative_to(ROOT)}")
    print(f"generated {len(made)} legs under {OUT_DIR.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

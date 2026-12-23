"""Role: build the transport-property bisect for the 736 K / darcy-high / 6e10 divergence.

Callers: run by hand (``python scripts/experiments/create_ax_T736_darcy_transport_probe.py``)
         then ``run_ax_T736_darcy_case.py``; evidence for
         ```` §5.

WHY.  The darcy-high sweep dies on every leg with ``darcy >= 1e8`` at t ~= 148-151 s,
right as the centre solid temperature crosses ~783 K; ``vmax`` then pins the 0.3
limiter and ``RHO`` ranges to 8603.  The documented *good* 6e10 lane
(````: kt/p7fam
family, "p7fam 六腿全跑完", 240k steps) differs from our benchmark config in
exactly three transport knobs -- it carries

    viscosity:            constant 1.5e-5     (we: sutherland As=1.67212e-06 Ts=170.672)
    thermalDiff:          derived            (we: constant 1e-5)
    conductivity:         polynomial kappa(T)(we: constant 0.0258)

and lands gas thermal diffusivity near 1e-4 m^2/s, whereas our constant 1e-5 m^2/s
is ~10x below the physical N2 value at 736 K (~1.07e-4 m^2/s) -- an under-diffusive
gas that cannot spread the reaction heat away from the axis hot spot.  This script
builds one-config-at-a-time legs so the blame is attributable, not guessed.

LEGS (all on benchmarks/park3_ax/ax_T736_park3_test1.yaml, endTime cut to 300 s):
  test1_alpha_1e4       fluid thermalDiff constant 1e-4  (physical N2 value at 736 K)
  test1_alpha_derived   fluid thermalDiff derived + kappa(T) polynomial (the kt recipe)
  test1_mu_const        viscosity constant 1.5e-5        (the kt viscosity)

Text surgery only (AGENTS R50): read-modify-write, explicit utf-8, LF kept.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/park3_ax/ax_T736_park3_test1.yaml"
OUT_DIR = ROOT / "benchmarks/park3_ax/darcy_high_transport"
RUN_ROOT = "runs/benchmarks/park3_ax/darcy_high_transport"
END_TIME_S = 300

ALPHA_CONST = "  thermalDiff:\n    type: constant\n    value: 1e-5\n"
COND_CONST = "  conductivity:\n    type: constant\n    value: 0.0258\n"
MU_SUTH = "  viscosity:\n    type: sutherland\n    As: 1.67212e-06\n    Ts: 170.672\n"
BASE_RUN = "runs/benchmarks/park3_ax/ax_T736_park3_v2/"
BASE_NAME = "  name: ax_T736_park3\n"
END_ANCHOR = "  endTime: 800"

KT_POLY = """  thermalDiff:
    type: derived
  conductivity:
    type: polynomial
    data:
    - -5.169808e-03
    - 3.701805e-05
    - 2.364851e-07
    - -5.761062e-11
    - 0.0
"""

MU_CONST = """  viscosity:
    type: constant
    value: 1.5e-5
"""


def _common(text: str, tag: str) -> str:
    for marker in (BASE_RUN, BASE_NAME, END_ANCHOR):
        if marker not in text:
            raise RuntimeError(f"base config changed: {marker!r} missing in {BASE}")
    text = text.replace(END_ANCHOR, f"  endTime: {END_TIME_S}", 1)
    text = text.replace(BASE_NAME, f"  name: ax_T736_{tag}\n", 1)
    return text.replace(BASE_RUN, f"{RUN_ROOT}/{tag}/")


def build(tag: str, kind: str) -> Path:
    text = BASE.read_text(encoding="utf-8")
    if kind == "alpha_1e4":
        if ALPHA_CONST not in text:
            raise RuntimeError("alpha anchor missing")
        text = text.replace(ALPHA_CONST, ALPHA_CONST.replace("1e-5", "1e-4"), 1)
    elif kind == "alpha_derived":
        if ALPHA_CONST not in text or COND_CONST not in text:
            raise RuntimeError("alpha/cond anchor missing")
        text = text.replace(ALPHA_CONST + COND_CONST, KT_POLY, 1)
    elif kind == "mu_const":
        if MU_SUTH not in text:
            raise RuntimeError("viscosity anchor missing")
        text = text.replace(MU_SUTH, MU_CONST, 1)
    else:  # pragma: no cover - programming error
        raise ValueError(kind)
    text = _common(text, tag)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"ax_T736_{tag}.yaml"
    path.write_text(text, encoding="utf-8", newline="")
    return path


LEGS = {
    "test1_alpha_1e4": "alpha_1e4",
    "test1_alpha_derived": "alpha_derived",
    "test1_mu_const": "mu_const",
}


def main() -> None:
    for tag, kind in LEGS.items():
        print(f"wrote {build(tag, kind).relative_to(ROOT)}  ({kind})")


if __name__ == "__main__":
    main()

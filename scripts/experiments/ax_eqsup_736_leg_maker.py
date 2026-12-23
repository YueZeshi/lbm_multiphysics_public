"""A/B leg: porousEquilibriumSuperficial: true on the 736 K baseline.

The equilibrium at `src/LBM/LBM_ax/_flow.py:119-143` multiplies the second-order
term by `scale = min(1/eps, 1e6)` unless `porousEquilibriumSuperficial` is set,
and no config in the corpus sets it - so every calibrated leg advects momentum
with an extra 1/eps inside the pellet.  This leg flips only that switch.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC = ROOT / "benchmarks/park3_ax/epsfit_2026-10-23/ax_T736_epsfit_e0.54.yaml"
DST = ROOT / "benchmarks/park3_ax/eqsup_736_2026-10-23/ax_T736_eqsup.yaml"
OLD = "ax_T736_epsfit_e0.54"
NEW = "ax_T736_eqsup"


def main() -> int:
    text = SRC.read_text(encoding="utf-8")
    n_name = text.count(OLD)
    if n_name != 5:
        print(f"expected 5 occurrences of {OLD} (name + 4 paths), got {n_name}")
        return 2
    text = text.replace(OLD, NEW)
    anchor = "flowProperties:\n"
    if text.count(anchor) != 1:
        print("flowProperties: not unique")
        return 2
    text = text.replace(
        anchor,
        anchor
        + "  # 2026-10-23 audit A/B: turn OFF the historical 1/eps amplification of the\n"
        + "  # second-order equilibrium term (see _flow.py _geq scale).\n"
        + "  porousEquilibriumSuperficial: true\n",
        1,
    )
    DST.parent.mkdir(parents=True, exist_ok=True)
    DST.write_text(text, encoding="utf-8", newline="\n")
    print(f"wrote {DST.relative_to(ROOT)} ({len(text.splitlines())} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

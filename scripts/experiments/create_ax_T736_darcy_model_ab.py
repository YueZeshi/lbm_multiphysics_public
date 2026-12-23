"""Generate the ``darcy``-vs-``darcy-high`` controlled A/B configs .

Role:
    Build two configs from ``benchmarks/park3_ax/ax_T736_park3_test1.yaml`` that
    differ from it ONLY in the drag lane (``porousModel``) and the coefficient,
    so a run pair isolates "model form" from "coefficient" — the earlier
    primary-vs-test1 comparison was confounded by fluid thermalDiff (1e-4 vs
    1e-5) and the Sutherland viscosity pair.

Callers:
    ``scripts/experiments/run_ax_T736_darcy_ab.sh`` (manual driver);
    ```` §3.6.

Text surgery (read/replace/write, LF preserved) per AGENTS R50 — no YAML
round-trip, so comments and quoting survive.

Usage:
    python scripts/experiments/create_ax_T736_darcy_model_ab.py
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks" / "park3_ax" / "ax_T736_park3_test1.yaml"
OUT = ROOT / "benchmarks" / "park3_ax"
RUN_ROOT = "runs/benchmarks/park3_ax/darcy_model_ab"
BASE_RUN = "runs/benchmarks/park3_ax/ax_T736_park3_v2/"

# (tag, drag lane, darcy coefficient in 1/m^2)
CASES = (
    ("2.5e06", "darcy", "2.5e6"),
    ("2.5e05", "darcy", "2.5e5"),
    ("2.5e04", "darcy", "2.5e4"),
)


def main() -> int:
    text = BASE.read_text(encoding="utf-8")
    for tag, lane, coef in CASES:
        out = text
        old_name = "\n  name: ax_T736_park3\n"
        assert out.count(old_name) == 1, out.count(old_name)
        out = out.replace(
            old_name,
            f"\n  name: ax_T736_{lane}_{tag.replace('.', '_')}\n",
        )
        old_poro = "porousModel: darcy-high\n      darcy: 6e10"
        assert out.count(old_poro) == 1, out.count(old_poro)
        out = out.replace(old_poro, f"porousModel: {lane}\n      darcy: {coef}")
        assert out.count(BASE_RUN) == 4, out.count(BASE_RUN)
        out = out.replace(BASE_RUN, f"{RUN_ROOT}/{tag}/")
        path = OUT / f"ax_T736_darcy_{lane}_{tag.replace('.', '_')}.yaml"
        path.write_text(out, encoding="utf-8", newline="")
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

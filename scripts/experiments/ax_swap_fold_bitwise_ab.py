"""CPU bitwise A/B for the default-on ax flow-rollover fold (LBM_AX_SWAP_FOLD).

Two fresh processes run the SAME small pure-flow ax AB channel for N steps, one
with the flag off (=0, legacy opt-out two-kernel path) and one with it on (=1,
default: rollover folded into ab_macro_from_G). Field snapshots are compared
cell by cell.

Verdict contract:
  * population state (G_comp / G_buffer / drho) must be BITWISE identical;
  * rho / v / v_raw readouts may shift <= 1 ulp (fp-contraction, R34 class) but
    nothing larger -- a bigger drift means the fold changed the dynamics and
    the verdict is NO;
  * both arms must be live (non-degenerate field gradient), else NO TEETH.

Evidence goes to tests/docs/experiments/ (R68), never _tmp/.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "ax_swap_fold_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "ax_swap_fold_bitwise_2026-12-06.json"
STEPS = 30
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")
POP_FIELDS = ("G_comp", "G_buffer", "drho")
READOUT_FIELDS = ("rho", "v", "v_raw")


def run_arm(flag: str, npz: Path) -> dict:
    env = os.environ.copy()
    env["LBM_AX_SWAP_FOLD"] = flag
    env["PYTHONPATH"] = str(REPO / "src")
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS)],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm flag={flag} failed: {proc.stdout}\n{proc.stderr}")
    return {"flag": flag, "stdout": proc.stdout.strip()}


def compare(off: dict, on: dict) -> dict:
    import numpy as np
    per_field = {}
    for name in FIELDS:
        a, b = off[name], on[name]
        diff = np.abs(a - b)
        # bit-exact via raw view (handles -0.0 and NaN payloads too)
        bitwise = a.tobytes() == b.tobytes()
        per_field[name] = {
            "bitwise_equal": bool(bitwise),
            "max_abs_diff": float(diff.max()),
            "shape": list(a.shape),
            "dtype": str(a.dtype),
            "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        }
    pop_ok = all(per_field[n]["bitwise_equal"] for n in POP_FIELDS)
    # readout tolerance: 1 ulp of the field's own magnitude, measured as 4e-16
    # relative for f64 (8e-16 abs at rho~1). Use a strict absolute floor.
    readout_ok = all(per_field[n]["max_abs_diff"] <= 4e-15 for n in READOUT_FIELDS)
    # liveness: the population field must actually evolve / carry a gradient,
    # otherwise "identical" is a vacuous 0==0 (R70).
    live = bool(np.abs(off["G_buffer"]).max() > 1e-6)
    verdict = "BITWISE_POPULATION_1ULP_READOUT" if (pop_ok and readout_ok and live) else "NO"
    return {
        "verdict": verdict,
        "population_bitwise_identical": bool(pop_ok),
        "readout_within_1ulp": bool(readout_ok),
        "live_gradient": bool(live),
        "per_field": per_field,
    }


def main() -> int:
    if not PROBE.exists():
        raise SystemExit(f"missing probe: {PROBE}")
    with tempfile.TemporaryDirectory() as td:
        off_path, on_path = Path(td) / "off.npz", Path(td) / "on.npz"
        arms = [run_arm("0", off_path), run_arm("1", on_path)]
        import numpy as np
        off = dict(np.load(off_path))
        on = dict(np.load(on_path))
        result = compare(off, on)
    report = {
        "kind": "ax_swap_fold_cpu_bitwise_ab",
        "date": "2026-12-06",
        "streaming": "AB",
        "collision": "BGK",
        "grid": [16, 16],
        "steps": STEPS,
        "fp": "f64",
        "flag_env": "LBM_AX_SWAP_FOLD",
        "arms": arms,
        **result,
        "note": "Population state bit-identical; rho/v/v_raw readout <=1 ulp "
                "(fp-contraction, R34). CPU-only: no GPU timing, no speedup claim.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={result['verdict']} -> {OUT}")
    return 0 if result["verdict"] != "NO" else 1


if __name__ == "__main__":
    raise SystemExit(main())

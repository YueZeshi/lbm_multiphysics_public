"""CPU bitwise A/B for skipping the pure-flow pyro no-op launch.

Role:
    Prove that flipping the ``_pyro_mass_source_strict`` default to False (which
    statically compiles the pyro injection block out of ``_step_ab`` when no
    temperature/chemistry/pyro-projection is active) is BITWISE identical to the
    shipped path on a pure-flow ax AB channel. This is the correctness half of
    the wall-clock A/B in ``ax_pyro_noop_gpu_ab.py``: a speedup is only a valid
    "no-op launch removal" if every dynamic field is cell-for-cell identical.

Callers:
    docs/dev/gpu-optimization-iteration-guide.md (ax launch section)
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PROBE = REPO / "scripts" / "experiments" / "ax_swap_fold_probe.py"
OUT = REPO / "tests" / "docs" / "experiments" / "ax_pyro_noop_bitwise_2026-12-07.json"
STEPS = 40
FIELDS = ("G_comp", "G_buffer", "rho", "v", "v_raw", "drho")


def extract_src(ref: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    data = subprocess.check_output(["git", "-C", str(REPO), "archive", ref, "src"])
    with tarfile.open(fileobj=io.BytesIO(data)) as tf:
        try:
            tf.extractall(dest, filter="data")
        except TypeError:
            tf.extractall(dest)


def transform_after(src_root: Path) -> None:
    p = src_root / "src" / "LBM" / "LBM_ax" / "_core.py"
    text = p.read_text(encoding="utf-8")
    old = "self._pyro_mass_source_strict = True"
    assert text.count(old) == 1, ("pyro default not unique", text.count(old))
    p.write_text(text.replace(old, "self._pyro_mass_source_strict = False"), encoding="utf-8")


def run_arm(src_root: Path, npz: Path) -> None:
    env = os.environ.copy()
    env["LBM_AX_SWAP_FOLD"] = "0"  # isolate from swap-fold flag
    env["PYTHONPATH"] = str(src_root / "src")
    env["TI_CPU_MULTI_THREAD"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[key] = "1"
    proc = subprocess.run(
        [sys.executable, str(PROBE), str(npz), str(STEPS)],
        env=env, capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
    )
    if proc.returncode != 0:
        raise RuntimeError(f"arm failed (src={src_root}): {proc.stdout}\n{proc.stderr}")


def compare(before: dict, after: dict) -> dict:
    import numpy as np
    per_field = {}
    for name in FIELDS:
        a, b = before[name], after[name]
        per_field[name] = {
            "bitwise_equal": bool(a.tobytes() == b.tobytes()),
            "max_abs_diff": float(np.abs(a - b).max()),
            "finite": bool(np.isfinite(a).all() and np.isfinite(b).all()),
        }
    all_eq = all(v["bitwise_equal"] for v in per_field.values())
    live = bool(np.abs(before["G_buffer"]).max() > 1e-6)
    verdict = "BITWISE_IDENTICAL" if (all_eq and live) else "NO"
    return {"verdict": verdict, "all_fields_bitwise_equal": bool(all_eq),
            "live_gradient": bool(live), "per_field": per_field}


def main() -> int:
    ref = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"],
                                  text=True, encoding="utf-8").strip()
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        before_root, after_root = td / "before", td / "after"
        extract_src(ref, before_root)
        extract_src(ref, after_root)
        transform_after(after_root)
        ab_npz, aa_npz = td / "before.npz", td / "after.npz"
        run_arm(before_root, ab_npz)
        run_arm(after_root, aa_npz)
        import numpy as np
        result = compare(dict(np.load(ab_npz)), dict(np.load(aa_npz)))
    report = {
        "kind": "ax_pyro_noop_cpu_bitwise_ab",
        "date": "2026-12-07",
        "tree": ref,
        "streaming": "AB", "collision": "BGK", "grid": [16, 16],
        "steps": STEPS, "fp": "f64", "swap_fold_flag": "0 (isolated)",
        "transform": "_pyro_mass_source_strict True -> False (pyro block compiled out)",
        **result,
        "note": "Pure flow: chemistry off => drho==0 => the pyro injection/reset "
                "kernel is a structural no-op. Both arms use LBM_AX_SWAP_FOLD=0. "
                "CPU-only: NO speedup claim; GPU wall-clock is a separate A/B.",
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"verdict={result['verdict']} -> {OUT}")
    return 0 if result["verdict"] != "NO" else 1


if __name__ == "__main__":
    raise SystemExit(main())

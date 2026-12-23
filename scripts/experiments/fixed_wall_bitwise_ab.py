"""Bit-level A/B for the fixed-temperature wall: does an unconfigured run change at all?

README 8.78 acceptance 3 requires that a case WITHOUT ``geometry.<zone>.fixedWall`` stay
bit-identical to the tree that had no such feature. The feature adds two Taichi fields
(``is_fixed_wall``, ``fixed_wall_temperature``) and one kernel that only launches when a cell is
flagged, so the claim is testable: run the same 3D thermal fixture on both trees and compare field
hashes.

Two trees, two processes: ``LBM`` cannot be imported twice from different paths in one interpreter,
so ``--mode ab`` spawns one ``--mode run`` subprocess per tree with ``PYTHONPATH`` pointing at that
tree's ``src``. R69: the hash covers every field the step writes.

Usage:
    python scripts/experiments/fixed_wall_bitwise_ab.py --ref <sha> [--steps 20]
    python scripts/experiments/fixed_wall_bitwise_ab.py --mode run --src <path-to-src>

exit 0 = hashes identical / run ok, 1 = differ, 2 = NO TEETH (run failed or field not finite).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile

FIELDS = ("rho", "TF.S", "TS.S", "TF.dS", "TS.dS")


def _hash(arr):
    import numpy as np

    a = np.ascontiguousarray(arr, dtype=np.float32)
    return hashlib.sha256(a.tobytes()).hexdigest()[:16]


def _make_solver():
    import numpy as np

    from LBM.LBM3D import LBM3DSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM3DSolver(
        X=0.008, Y=0.008, Z=0.008, dx=0.001, dt=1e-5,
        name="fw_ab", isThermal=True, isChemical=False,
        streaming_model=STREAMING_MODEL.AB, collision_model=COLLISION_MODEL.BGK,
    )
    s.set_fluid_Trange([300.0, 1300.0])
    s.set_solid_Trange([300.0, 1300.0])
    s.set_fluid_thermal_diff(3e-3)
    s.set_solid_thermal_diff(3e-3)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4 + [BC_FLOW.wall, BC_FLOW.wall])
    solid = np.zeros((s.nx, s.ny, s.nz))
    solid[3, :, :] = 1.0
    solid[6, 2:6, 2:6] = 1.0
    s.set_porous_solid(solid, 0.0, 630.0, exchange_surface=1.0e4, exchange_coef=2.0)
    cold = (305.0 - 300.0) / 1000.0
    s.TS.S.fill(cold)
    s.TF.S.fill(cold)
    # A hot shell at the IC, so the step actually moves a temperature gradient (a uniform field
    # would make "identical" a vacuous claim -- R70).
    hot = np.full((s.nx, s.ny, s.nz), cold, dtype=np.float32)
    hot[3, :, :] = (900.0 - 300.0) / 1000.0
    s.TS.S.from_numpy(hot)
    s.init_kernel()
    return s


def _run(steps: int) -> int:
    import numpy as np
    import taichi as ti

    # The solver is built directly (no config loader), so nothing has called ti.init yet. Both trees
    # must initialise identically or the comparison is vacuous (R64). CPU/1 thread mirrors the slow
    # gate's fixture (`tests/conftest.py:66`), and keeps the two processes off the GPU.
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, debug=False)
    s = _make_solver()
    for _ in range(steps):
        s.step()
    import LBM as _lbm_pkg

    out = {
        "steps": steps,
        "has_fixed_wall_api": hasattr(s, "set_fixed_wall_temperature"),
        "lbm_file": _lbm_pkg.__file__,
    }
    for name in FIELDS:
        obj = s
        for part in name.split("."):
            obj = getattr(obj, part)
        arr = obj.to_numpy() if hasattr(obj, "to_numpy") else obj
        if not np.all(np.isfinite(arr)):
            print("NO TEETH: non-finite field " + name)
            return 2
        out[name] = _hash(arr)
    print("RESULT " + json.dumps(out))
    return 0


def _extract(ref: str, dest: str) -> str:
    """``git archive <ref> src`` into dest; returns the src path (R69 isolated tree)."""
    proc = subprocess.run(
        ["git", "archive", "--format=zip", ref, "src"],
        capture_output=True, check=False,
    )
    if proc.returncode != 0:
        raise SystemExit(f"git archive {ref} failed: {proc.stderr.decode('utf-8', 'replace')}")
    zpath = os.path.join(dest, "tree.zip")
    with open(zpath, "wb") as fh:
        fh.write(proc.stdout)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(dest)
    return os.path.join(dest, "src")


def _spawn(src: str, steps: int) -> dict:
    env = dict(os.environ)
    env["PYTHONPATH"] = src
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS", "TI_CPU_MULTI_THREAD"):
        env[key] = "1" if key != "TI_CPU_MULTI_THREAD" else "0"
    cmd = [sys.executable, os.path.abspath(__file__), "--mode", "run",
           "--src", src, "--steps", str(steps)]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", env=env, check=False)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            out = json.loads(line[len("RESULT "):])
            got = os.path.normcase(os.path.abspath(str(out.get("lbm_file", ""))))
            want = os.path.normcase(os.path.abspath(src))
            if not got.startswith(want):
                raise SystemExit(
                    "NO TEETH: the subprocess imported LBM from " + got
                    + " instead of " + want
                )
            return out
    raise SystemExit(
        "NO TEETH: subprocess for " + src + " produced no RESULT (exit "
        + str(proc.returncode) + ")\n" + proc.stdout[-2000:] + "\n" + proc.stderr[-2000:]
    )


def main(argv) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("ab", "run"), default="ab")
    parser.add_argument("--src", default=None, help="--mode run: the src directory to import")
    parser.add_argument("--ref", default="HEAD", help="--mode ab: the reference tree to isolate")
    parser.add_argument("--steps", type=int, default=20)
    args = parser.parse_args(argv[1:])

    if args.mode == "run":
        if args.src:
            sys.path.insert(0, args.src)
        return _run(args.steps)

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    new_src = os.path.join(repo, "src")
    with tempfile.TemporaryDirectory(prefix="fw_ab_") as tmp:
        old_src = _extract(args.ref, tmp)
        old = _spawn(old_src, args.steps)
        new = _spawn(new_src, args.steps)

    print(f"reference tree ({args.ref}): {old}")
    print(f"working tree           : {new}")
    differing = [k for k in FIELDS if old.get(k) != new.get(k)]
    print(f"steps={args.steps} fields={len(FIELDS)} differing={differing or 'none'}")
    if differing:
        print("FAIL: an unconfigured (no fixedWall) run is NOT bit-identical")
        return 1
    print("OK: unconfigured run is bit-identical to the reference tree")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

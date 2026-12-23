# -*- coding: utf-8 -*-
"""DEM physical-separation performance probe: LBM-only vs LBM+DEM, CPU/GPU.

Answers the one question the pure-DEM probe cannot: how much does attaching the
DEM granular subsystem cost a running LBM solver?  Two arms are timed on the
**same** 2D case built from the shared ``configs/dem_freefall_2d.yaml`` (schema
unchanged, R49):

  * ``lbm-only``  — a bare LBM solver stepping the fluid.
  * ``lbm-dem``   — the same solver with a two-way ``LbmCoupler`` attached via
                    ``LBM.config._dem_loader.load_dem_model``, stepping fluid
                    AND DEM each frame (the real coupling path).

The ratio ``ms(lbm-dem) / ms(lbm-only)`` is the coupling cost multiplier.

Backend handling: an upfront probe tries ``ti.init(arch=ti.cuda)`` in a separate
process.  When a CUDA backend is unavailable (this host has only an Intel iGPU),
the arms run on CPU and the GPU row is recorded as ``unavailable`` with the
exact failure reason — never as a measurement.  When CUDA is present, both arms
run on GPU as well.

Each arm runs in its own subprocess (R60: no two Taichi solvers in one process),
warms up before timing (R67) and prints one JSON line.  The parent orchestrates,
computes the ratio and writes the dated evidence JSON.

Usage (repo root):
  .venv/Scripts/python.exe scripts/experiments/dem_coupling_perf_probe_2026-12-01.py
"""
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "TI_CPU_MULTI_THREAD",
):
    os.environ.setdefault(_name, "1")

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "dem_freefall_2d.yaml"
OUT = ROOT / "tests/docs/experiments/dem_coupling_perf_probe_2026-12-01.json"
WARMUP = 20
TIMED = 100
PASSES = 5  # median of independent timed windows (see run_arm docstring)


def git_short():
    out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8",
                         errors="replace", check=False)
    return out.stdout.strip() or "unknown"


def emit(obj):
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")


def detect_backend():
    """Try a CUDA init in a clean subprocess; report availability + reason."""
    code = (
        "import json,taichi as ti\n"
        "try:\n"
        "    ti.init(arch=ti.cuda)\n"
        "    a=str(ti.lang.impl.current_cfg().arch)\n"
        "    # taichi silently falls back to x64 when no nvidia driver is present.\n"
        "    ok = ('cuda' in a.lower())\n"
        "    print(json.dumps({'cuda':ok,'arch':a,\n"
        "                      'reason':'' if ok else 'ti.init(arch=cuda) fell back to '+a}))\n"
        "except Exception as e:\n"
        "    print(json.dumps({'cuda':False,'arch':'','reason':str(e)[:400]}))\n"
    )
    p = subprocess.run([sys.executable, "-c", code], cwd=ROOT,
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", check=False)
    line = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
    if line:
        try:
            return json.loads(line[-1])
        except json.JSONDecodeError:
            pass
    return {"cuda": False, "arch": "", "reason": (p.stderr or p.stdout)[:400]}


def build_case(arch):
    """Construct solver + coupled DEM from the shared YAML (schema unchanged)."""
    import numpy as np
    import taichi as ti

    arch_obj = ti.cuda if arch == "cuda" else ti.cpu
    ti.init(arch=arch_obj, default_fp=ti.f64, cpu_max_num_threads=1)

    from LBM.config import load_config
    from LBM.config._dem_loader import load_dem_model
    from LBM.LBM2D import LBM2DSolver

    doc = load_config(str(CFG), plain=True)
    dx = float(doc["spaceControl"]["DX"])
    dt = float(doc["timeControl"]["DT"])
    geom = doc["spaceControl"]["geometry"]
    nx = int(round(float(geom[0]) / dx))
    ny = int(round(float(geom[1]) / dx))

    lb = LBM2DSolver(X=nx * dx, Y=ny * dx, dx=dx, dt=dt)
    lb.keep_initial_fields = True
    lb.init_simulation()

    # Enable two-way coupling without changing the YAML schema: same keys, only
    # the enum value of coupling.mode is switched off -> two-way for this arm.
    block = json.loads(json.dumps(doc["demModel"], default=str))
    block.setdefault("coupling", {})["mode"] = "two-way"
    coupled_doc = dict(doc)
    coupled_doc["demModel"] = block
    system = load_dem_model(coupled_doc, lb)
    n_active = getattr(system, "n_active", 0)
    if hasattr(n_active, "to_numpy"):
        n_active = int(np.asarray(n_active.to_numpy()).reshape(-1)[0])
    return lb, system, {"nx": nx, "ny": ny, "dx": dx, "dt": dt,
                        "particles": int(n_active)}


def run_arm(arch, mode):
    """Warm up and time one arm in this (isolated) process; print JSON.

    Several passes are timed and the median is reported: this host runs other
    work in parallel, and a single short window is easily perturbed (measured
    2.0x vs 4.4x for the same fixture across two single-pass runs).  The median
    plus the full pass list makes the reading auditable rather than a lottery.
    """
    import statistics
    import time

    lb, system, meta = build_case(arch)
    if mode == "lbm-only":
        # Detach DEM so the force hook sees _has_dem == False, i.e. a pure fluid
        # step.  No DEM kernel is launched at all in this arm.
        lb.dem = None
        lb._has_dem = False
        for _ in range(WARMUP):
            lb.step()
    else:
        for _ in range(WARMUP):
            lb.step()
            system.step(1)

    passes_ms = []
    for _ in range(PASSES):
        t0 = time.perf_counter()
        for _ in range(TIMED):
            lb.step()
            if mode != "lbm-only":
                system.step(1)
        t1 = time.perf_counter()
        passes_ms.append((t1 - t0) * 1000.0 / TIMED)
    emit({"arch": arch, "mode": mode,
          "ms_per_frame": statistics.median(passes_ms),
          "passes_ms_per_frame": passes_ms,
          "warmup": WARMUP, "timed": TIMED, "passes": PASSES, "meta": meta})


def orchestrate():
    import taichi as ti

    backend = detect_backend()
    arches = ["cpu"]
    if backend["cuda"]:
        arches.append("cuda")
    rows = []
    for arch in arches:
        per_mode = {}
        for mode in ("lbm-only", "lbm-dem"):
            p = subprocess.run(
                [sys.executable, __file__, "arm", "--arch", arch, "--mode", mode],
                cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                errors="replace", check=False)
            lines = [ln for ln in p.stdout.splitlines() if ln.strip().startswith("{")]
            if not lines or p.returncode != 0:
                rows.append({"arch": arch, "mode": mode, "state": "failed",
                             "reason": (p.stderr or p.stdout)[-500:]})
                continue
            res = json.loads(lines[-1])
            res["state"] = "measured"
            per_mode[mode] = res
            rows.append(res)
        if {"lbm-only", "lbm-dem"} <= per_mode.keys():
            base = per_mode["lbm-only"]["ms_per_frame"]
            coupled = per_mode["lbm-dem"]["ms_per_frame"]
            rows.append({"arch": arch, "mode": "ratio",
                         "dem_over_lbm": coupled / base if base else None,
                         "delta_ms_per_frame": coupled - base})

    payload = {
        "commit": git_short(),
        "date": "2026-12-01",
        "machine": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "taichi": ".".join(str(x) for x in ti.__version__[:3]),
            "cpu_count": os.cpu_count(),
        },
        "backend_probe": backend,
        "note": ("LBM-only vs LBM+DEM with a two-way LbmCoupler, same shared "
                 "configs/dem_freefall_2d.yaml (demModel schema unchanged); "
                 "coupling.mode switched off->two-way in memory only. "
                 "GPU row is 'unavailable' when ti.cuda cannot initialise; "
                 "it is never reported as a measurement."),
        "rows": rows,
    }
    if not backend["cuda"]:
        payload["rows"].append({
            "arch": "cuda", "mode": "lbm-only/lbm-dem", "state": "unavailable",
            "reason": backend["reason"],
        })
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                   encoding="utf-8", newline="\n")
    for row in rows:
        emit(row)
    sys.stderr.write(f"wrote {OUT.relative_to(ROOT)}\n")


def main(argv):
    if argv and argv[0] == "arm":
        arch = argv[argv.index("--arch") + 1]
        mode = argv[argv.index("--mode") + 1]
        run_arm(arch, mode)
        return 0
    orchestrate()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

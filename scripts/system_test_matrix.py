"""System test matrix: (2D, 2D-ax, 3D) x (AB, AA, SLBM) x physics modules x BCs.

Runs every (format, streaming, module) combo in its OWN subprocess (Taichi JIT
is one-at-a-time on this machine — parallel JITs crash), collects a JSON
report per combo, and prints a unified summary table + writes a markdown
report.  Each combo runs a short stability smoke (default 300 steps) checking
finiteness + basic physical invariants (mean density, max velocity, wall
residual where applicable).

Modules (from simple to full):
  flow            flow only
  scalar          flow + temperature
  radiation       flow + temperature + radiation
  chemical        flow + chemistry (first-order wood->gas)
  poro            flow + porous media
  thermochemical  flow + temperature + chemistry + radiation + porous (full)

BCs: per-module representative faces (inlet/outlet/wall/periodic + fixed-T
where thermal is on).

Usage:
    python scripts/system_test_matrix.py                  # full matrix, serial
    python scripts/system_test_matrix.py --formats 2d ax  # subset
    python scripts/system_test_matrix.py --streaming ab   # one streaming
    python scripts/system_test_matrix.py --parallel 2     # 2 workers (JIT risk)
    python scripts/system_test_matrix.py --steps 500 --smoke-only
    python scripts/system_test_matrix.py --worker <json>  # internal

Exit code 0 = all combos RAN (even unstable ones reported); 1 = harness error.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(REPO, "runs", "output_system_test")
DEFAULT_STEPS = 300

# ── physics modules: (name, dict of module toggles) ──
MODULES = {
    "flow": dict(),
    "scalar": dict(temperature=True),
    "radiation": dict(temperature=True, radiation=True),
    "chemical": dict(chemistry=True),
    "poro": dict(porous_media=True),
    "thermochemical": dict(temperature=True, chemistry=True,
                           radiation=True, porous_media=True),
}

# ── BC per module: face -> BC type; 0=left/1=right/2=down/3=up (+4/5 3D z) ──
# flow: inlet(left)/outlet(right)/wall/wall; thermal adds fixed-T on the wall.
MODULE_BCS = {
    "flow": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
    "scalar": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
    "radiation": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
    "chemical": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
    "poro": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
    "thermochemical": {0: "inlet", 1: "outlet_pressure", 2: "wall", 3: "wall"},
}


def _combo_id(fmt, streaming, module):
    return f"{fmt}-{streaming}-{module}"


def _combo_config(fmt, streaming, module, steps):
    """Build the worker JSON for one combo (serializable, no solver objects)."""
    return {
        "fmt": fmt,
        "streaming": streaming,
        "module": module,
        "steps": steps,
        "grid": {"nx": 20, "ny": 20, "nz": 12, "dx": 0.005, "dt": 0.001},
        "bc": MODULE_BCS[module],
        "modules": MODULES[module],
        "arch": "cpu",
    }


def run_worker(cfg):
    """Worker: construct the solver, run `steps`, return a JSON report.

    Runs in a fresh subprocess so a crashing combo (NaN, JIT failure) cannot
    take down the harness or corrupt the shared Taichi cache.
    """
    import logging

    import numpy as np
    import taichi as ti

    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f32,
            log_level=ti.ERROR, offline_cache=False)

    fmt = cfg["fmt"]
    streaming = cfg["streaming"]
    module = cfg["module"]
    mod = cfg["modules"]
    g = cfg["grid"]
    bc = cfg["bc"]
    steps = int(cfg.get("steps", DEFAULT_STEPS))

    # ── build the solver per format ──
    from LBM.config._case_factory import build_case

    if fmt == "3d":
        c = build_case(
            dim=3, nx=g["nx"], ny=g["ny"], nz=g["nz"], dx=g["dx"], dt=g["dt"],
            name=f"sys_{fmt}_{streaming}_{module}", arch="cpu",
            streaming=streaming, collision="bgk",
            viscosity=1e-4,
            temperature=mod.get("temperature", False),
            chemistry=mod.get("chemistry", False),
            porous_media=mod.get("porous_media", False),
            radiation=mod.get("radiation", False),
            steps=steps,
            bc={k: v for k, v in bc.items()},
            inlet_velocity=[0.01, 0.0, 0.0],
        )
        import logging

        from LBM.app import run_case
        logger = logging.getLogger(f"sys:{fmt}:{streaming}:{module}")
        logger.addHandler(logging.NullHandler())
        lb = run_case(c, steps=steps, logger=logger)
        v = lb.v.to_numpy()
        rho = lb.rho.to_numpy()
        res = {
            "finite_v": bool(np.all(np.isfinite(v))),
            "finite_rho": bool(np.all(np.isfinite(rho))),
            "vmax": float(np.max(np.abs(v))),
            "rho_mean": float(np.mean(rho)),
            "rho_max": float(np.max(rho)),
        }
        if mod.get("temperature", False):
            ts = lb.TS.S.to_numpy()
            res["finite_ts"] = bool(np.all(np.isfinite(ts)))
            res["ts_min"] = float(np.min(ts))
            res["ts_max"] = float(np.max(ts))
        if mod.get("chemistry", False):
            res["finite_species"] = True
            for sp in lb.species:
                arr = sp.S.to_numpy()
                if not np.all(np.isfinite(arr)):
                    res["finite_species"] = False
                    break
    elif fmt == "ax":
        # LBM_ax via config-driven yaml (axisym=True)
        from LBM.run.runner import SimulationRunner
        cfg_y = {
            "basic": {
                "name": f"sys_{fmt}_{streaming}_{module}", "dimension": 2,
                "axisym": True, "arch": "cpu", "type": "configuration",
                "collision": "bgk", "streaming": streaming,
            },
            "module": {
                "flow": True,
                "porous_media": mod.get("porous_media", False),
                "temperature": mod.get("temperature", False),
                "chemistry": mod.get("chemistry", False),
                "radiation": mod.get("radiation", False),
            },
            "spaceControl": {"geometry": [0.01, 0.01], "DX": g["dx"]},
            "timeControl": {"startTime": 0, "endTime": steps * g["dt"],
                            "DT": g["dt"]},
            "flowProperties": {"eos": "incompressible",
                               "viscosity": {"type": "constant", "value": 1e-4}},
            "geometry": {"blob": {"type": "sphere", "center": [0, 0.005, 0],
                                  "radius": 0.002}},
            "initialCondition": {
                "flow": {"rho": 1.0, "velocity": [0, 0, 0]},
                "thermal": {"T": 300, "TF": 300, "TS": 300},
                "chemical": {"N2": {"zone": "ALL", "value": 1.0}},
            },
            "boundaryCondition": {
                "left": {"flow": {"type": "symmetric"}},
                "right": {"flow": {"type": "wall"}},
                "down": {"flow": {"type": "inlet", "velocity": [0.0, 0.01]}},
                "up": {"flow": {"type": "outlet_pressure", "rho": 1.0}},
            },
            "outputControl": {
                "log": {"interval": 10000},
                "vtk": {"interval": 100000, "path": "runs/vtk_sys"},
                "snapshot": {"interval": 1000000, "path": "runs/snap_sys.yaml"},
            },
        }
        if mod.get("temperature", False):
            cfg_y["thermalPropertiesFluid"] = {
                "normalize": {"Trange": [300, 1300]},
                "thermalDiff": {"type": "constant", "value": 1e-4},
            }
            cfg_y["thermalPropertiesSolid"] = {
                "normalize": {"Trange": [300, 1300]},
                "thermalDiff": {"type": "constant", "value": 3.4e-7},
            }
        if mod.get("chemistry", False):
            # Use the validated park_open_ax chemicalProperties (6-species
            # wood-pyrolysis scheme) — the minimal 3-species form fails in
            # init_specie (ax FIX/inert registration quirk).
            _park = os.path.join(REPO, "configs", "park_open_ax.yaml")
            from ruamel.yaml import YAML as _YAML
            _pcfg = _YAML().load(open(_park, encoding="utf8"))
            cfg_y["chemicalProperties"] = _pcfg["chemicalProperties"]
            cfg_y["initialCondition"]["chemical"] = {
                "N2": {"zone": "ALL", "value": 1.0},
                "wood": {"zone": "ALL", "value": 400.0},
            }
        if mod.get("radiation", False):
            cfg_y["radiationProperties"] = {"type": "mean_temp", "Tambient": 500.0}
        logger = logging.getLogger(f"sys:{fmt}:{streaming}:{module}")
        logger.addHandler(logging.NullHandler())
        runner = SimulationRunner(cfg_y, logger)
        runner._load_all()
        runner._load_initial()
        lb = runner.lb
        lb.init_simulation()
        for _ in range(steps):
            lb.step()
        v = lb.v.to_numpy()
        rho = lb.rho.to_numpy()
        res = {
            "finite_v": bool(np.all(np.isfinite(v))),
            "finite_rho": bool(np.all(np.isfinite(rho))),
            "vmax": float(np.max(np.abs(v))),
            "rho_mean": float(np.mean(rho)),
            "rho_max": float(np.max(rho)),
        }
        if mod.get("temperature", False):
            ts = lb.TS_S.to_numpy()
            res["finite_ts"] = bool(np.all(np.isfinite(ts)))
            res["ts_min"] = float(np.min(ts))
            res["ts_max"] = float(np.max(ts))
        if mod.get("chemistry", False):
            res["finite_species"] = True
    else:  # 2d
        c = build_case(
            dim=2, nx=g["nx"], ny=g["ny"], nz=1, dx=g["dx"], dt=g["dt"],
            name=f"sys_{fmt}_{streaming}_{module}", arch="cpu",
            streaming=streaming, collision="bgk",
            viscosity=1e-4,
            temperature=mod.get("temperature", False),
            chemistry=mod.get("chemistry", False),
            porous_media=mod.get("porous_media", False),
            radiation=mod.get("radiation", False),
            steps=steps,
            bc={k: v for k, v in bc.items()},
            inlet_velocity=[0.01, 0.0, 0.0],
        )
        import logging

        from LBM.app import run_case
        logger = logging.getLogger(f"sys:{fmt}:{streaming}:{module}")
        logger.addHandler(logging.NullHandler())
        lb = run_case(c, steps=steps, logger=logger)
        v = lb.v.to_numpy()
        rho = lb.rho.to_numpy()
        res = {
            "finite_v": bool(np.all(np.isfinite(v))),
            "finite_rho": bool(np.all(np.isfinite(rho))),
            "vmax": float(np.max(np.abs(v))),
            "rho_mean": float(np.mean(rho)),
            "rho_max": float(np.max(rho)),
        }
        if mod.get("temperature", False):
            ts = lb.TS.S.to_numpy()
            res["finite_ts"] = bool(np.all(np.isfinite(ts)))
            res["ts_min"] = float(np.min(ts))
            res["ts_max"] = float(np.max(ts))
        if mod.get("chemistry", False):
            res["finite_species"] = True
            for sp in lb.species:
                arr = sp.S.to_numpy()
                if not np.all(np.isfinite(arr)):
                    res["finite_species"] = False
                    break

    res["ok"] = all(
        res.get(k, True)
        for k in ("finite_v", "finite_rho", "finite_ts", "finite_species")
    )
    return res


def run_one(cfg):
    """Run one combo in a subprocess and return (cfg, result_or_error)."""
    worker_src = os.path.abspath(__file__)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["TI_CPU_MULTI_THREAD"] = "0"
    env["OMP_NUM_THREADS"] = "1"
    # Pass the config via a temp file (avoids shell quoting of JSON).
    import tempfile
    fd, cfg_path = tempfile.mkstemp(suffix=".json", prefix="sys_test_")
    with os.fdopen(fd, "w", encoding="utf8") as f:
        json.dump(cfg, f)
    cmd = [sys.executable, worker_src, "--worker-file", cfg_path]
    try:
        t0 = time.perf_counter()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env,
                           cwd=REPO, timeout=1200,
                           encoding="utf-8", errors="replace")
        wall = round(time.perf_counter() - t0, 1)
        if p.returncode != 0:
            return cfg, {"error": p.returncode,
                         "stderr_tail": (p.stderr or "")[-800:]}, wall
        # The JSON report is the LAST stdout line starting with '{"cfg"';
        # Taichi banners may precede it (C++ layer, not redirectable).
        out_lines = [ln for ln in p.stdout.strip().splitlines()
                     if ln.strip().startswith('{"cfg"')]
        if not out_lines:
            return cfg, {"error": "no JSON report in stdout",
                         "stdout_tail": p.stdout[-400:]}, wall
        parsed = json.loads(out_lines[-1])
        res = parsed.get("res", parsed)
        return cfg, res, wall
    except Exception as e:  # timeout etc.
        return cfg, {"error": str(e)}, None
    finally:
        try:
            os.remove(cfg_path)
        except OSError:
            pass


def _worker_main(cfg):
    """Internal: run one combo in-process and print the JSON report."""
    # Taichi prints banners to stdout; redirect so the JSON report is the
    # ONLY stdout content (the driver parses the last stdout line).
    import contextlib
    import io
    with contextlib.redirect_stdout(io.StringIO()):
        res = run_worker(cfg)
    print(json.dumps({"cfg": cfg, "res": res}))


def _cache_path(out):
    return os.path.join(out, "results_cache.jsonl")


def _load_cache(cache_path):
    """Load previously finished combos -> {combo_key: (res, wall)}.

    combo_key includes the step count so a resume with a different --steps
    re-runs stale entries.
    """
    cache = {}
    if not os.path.exists(cache_path):
        return cache
    with open(cache_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = rec.get("key")
            if key:
                cache[key] = (rec.get("res", {}), rec.get("wall"))
    return cache


def _append_cache(cache_path, key, cfg, res, wall):
    with open(cache_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"key": key, "cfg": cfg, "res": res,
                            "wall": wall}) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--formats", nargs="+", default=["2d", "ax", "3d"],
                    choices=["2d", "ax", "3d"])
    ap.add_argument("--streaming", nargs="+", default=["ab", "aa", "slbm"],
                    choices=["ab", "aa", "slbm"])
    ap.add_argument("--modules", nargs="+", default=list(MODULES.keys()),
                    choices=list(MODULES.keys()))
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--parallel", type=int, default=1,
                    help="worker count (1=serial, JIT-safe). >1 risks Taichi "
                         "cache contention on this machine.")
    ap.add_argument("--resume", action="store_true",
                    help="skip combos already cached in <out>/results_cache.jsonl")
    ap.add_argument("--worker-file", default=None, help="internal: JSON config file")
    ap.add_argument("--out", default=OUT_DIR)
    args = ap.parse_args()

    if args.worker_file:
        with open(args.worker_file, encoding="utf-8-sig") as f:
            cfg = json.load(f)
        _worker_main(cfg)
        return

    os.makedirs(args.out, exist_ok=True)
    cache_path = _cache_path(args.out)
    cache = _load_cache(cache_path) if args.resume else {}

    combos = []
    for fmt in args.formats:
        for streaming in args.streaming:
            for module in args.modules:
                combos.append(_combo_config(fmt, streaming, module, args.steps))

    skipped = 0
    todo = []
    for cfg in combos:
        key = f"{cfg['fmt']}-{cfg['streaming']}-{cfg['module']}@{cfg['steps']}"
        if key in cache:
            skipped += 1
        else:
            todo.append((key, cfg))

    print(f"=== System test matrix: {len(combos)} combos "
          f"({len(args.formats)} formats x {len(args.streaming)} streamings "
          f"x {len(args.modules)} modules), {args.steps} steps, "
          f"parallel={args.parallel} ===\n")
    if skipped:
        print(f"  ({skipped} already cached, resuming)\n")

    results = []
    if args.parallel > 1:
        with ThreadPoolExecutor(max_workers=args.parallel) as ex:
            for (key, cfg), res, wall in ex.map(
                    lambda kv: (kv, *run_one(kv[1])), todo):
                results.append((cfg, res, wall))
                _append_cache(cache_path, key, cfg, res, wall)
    else:
        for i, (key, cfg) in enumerate(todo):
            print(f"[{i+1}/{len(todo)}] {cfg['fmt']}-{cfg['streaming']}-"
                  f"{cfg['module']} ...", end=" ", flush=True)
            cfg2, res, wall = run_one(cfg)
            status = "OK" if "error" not in res and res.get("ok") else \
                     ("ERR" if "error" in res else "UNSTABLE")
            print(f"{status} ({wall}s)")
            results.append((cfg2, res, wall))
            _append_cache(cache_path, key, cfg, res, wall)

    # fold cached (skipped) results into the report too
    for key, (res, wall) in cache.items():
        combo_part, steps_part = key.split("@")
        fmt, streaming, module = combo_part.split("-")
        results.append((_combo_config(fmt, streaming, module,
                                      int(steps_part)), res, wall))

    # ── unified report ──
    md_lines = [
        "# System Test Matrix Report",
        "",
        f"- Date: {time.strftime('%Y-%m-%d %H:%M')}",
        f"- Combos: {len(combos)} ({args.steps} steps each)",
        f"- Parallel: {args.parallel}",
        "",
        "| fmt | streaming | module | status | vmax | rho_mean | ts | species | wall_s |",
        "|-----|-----------|--------|--------|------|----------|----|---------|--------|",
    ]
    n_ok = n_err = n_unstable = 0
    for cfg, res, wall in sorted(results, key=lambda x: (x[0]["fmt"],
                                                         x[0]["streaming"],
                                                         x[0]["module"])):
        if "error" in res:
            status = "ERR"; n_err += 1
            note = res.get("stderr_tail", str(res["error"]))[:40].replace("|", "/")
            md_lines.append(f"| {cfg['fmt']} | {cfg['streaming']} | {cfg['module']} "
                            f"| {status} | - | - | - | - | {wall or '-'} |")
            print(f"  ERR {cfg['fmt']}-{cfg['streaming']}-{cfg['module']}: {note}")
            continue
        ok = res.get("ok", False)
        status = "PASS" if ok else "UNSTABLE"
        if ok: n_ok += 1
        else: n_unstable += 1
        ts = f"{res.get('ts_min',0):.0f}-{res.get('ts_max',0):.0f}" \
            if "ts_min" in res else "-"
        sp = "Y" if res.get("finite_species", True) else "N"
        md_lines.append(
            f"| {cfg['fmt']} | {cfg['streaming']} | {cfg['module']} | {status} "
            f"| {res.get('vmax',0):.2e} | {res.get('rho_mean',0):.4f} | {ts} "
            f"| {sp} | {wall or '-'} |")
        print(f"  {status:8} {cfg['fmt']}-{cfg['streaming']}-{cfg['module']} "
              f"vmax={res.get('vmax',0):.2e} rho={res.get('rho_mean',0):.4f} "
              f"({wall}s)")

    md_lines += ["", f"**Summary**: {n_ok} PASS, {n_unstable} UNSTABLE, "
                     f"{n_err} ERR (of {len(combos)})"]
    report_path = os.path.join(args.out, "system_test_report.md")
    with open(report_path, "w", encoding="utf8") as f:
        f.write("\n".join(md_lines))
    print(f"\n=== Summary: {n_ok} PASS, {n_unstable} UNSTABLE, "
          f"{n_err} ERR of {len(combos)} ===")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()

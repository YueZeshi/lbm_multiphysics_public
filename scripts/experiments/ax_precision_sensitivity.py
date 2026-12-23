"""ax precision sensitivity: how do f32 / f64 / f16 change the pyrolysis anchors?

Motivation (user question): "we met cpu/gpu f32/f64 inconsistency during development --
does our algorithm really depend on floating-point precision?"  This instrument moves
that question from code reading to a reproduction-ready measurement: same config, same
grid, same initial state, the ONLY difference is ti.init(default_fp=...), and we read
te / TS_center / yields -- the pyrolysis anchors themselves.

## Feasibility boundary measured ON THIS MACHINE (recorded so nobody re-treads it)

  * ti.f16 EXISTS and works on the CPU (x64) backend: ti.init(default_fp=ti.f16)
    succeeds and every bare ti.field(dtype=float) resolves to f16.
  * ti.f8 DOES NOT EXIST (hasattr(ti,'f8') == False).  Taichi 1.7.4 ships only
    f16/f32/f64 (plus i*/u*).  ti.types.quant.float(exp,frac) can construct an
    8-bit quantised type, but the CPU/LLVM backend refuses it outright
    ("compute_type_->is_primitive(f32)" assertion while building it;
    "[llvm_context.cpp:get_data_type] Not supported" when a field uses it), and
    default_fp rejects a quant dtype ("cannot pickle ...Type object").
    => the f8 arm is NOT RUNNABLE here.  That is a measured non-availability,
       not an untried branch.
  * the loader whitelist PRECISION_TYPES covers only f32/f64 (normalize_precision
    raises on anything else, e.g. f128).  This instrument does NOT edit repo
    source: it widens the whitelist and wraps ti.init inside the CHILD process,
    driven by the env var LBM_FORCE_PRECISION, so f16 passes the loader without
    touching any yaml.

## One leg per process (hard constraint)

CONTRIBUTING.md records that accumulating ~9 Taichi solvers in one process causes an
access violation at kernel launch.  Each precision therefore runs in its own
subprocess; the parent only summarises.  This also isolates the offline kernel
cache: on this machine the cache lives in C:\taichi_cache\ticache and is keyed BY
PRECISION (the same kernel text reads different values under f32 vs f64 and both
are stable on re-run), so there is no "f32 cache masquerading as f64" false
experiment here.

## Criteria (pre-registered; not reworded after the run)

For each precision, read the same anchor set and compare against the highest
available precision:

  1. feasibility: does the leg reach the window end finite?
  2. te10 / te50 / te90 (wood fallen to 0.10/0.50/0.90 of m0)
  3. TS centre peak / TS field max / TF field max / v_max
  4. char / intermediate / in-domain subtotal terminal values
  5. wood/tar/syngas outlet cumulative flux
  6. mass residual m0 - (in-domain + exported)

Reading of the sensitivity: how many % does each anchor move per precision step,
set against the OF benchmark gaps (te10 +8.8 %, char -6.2 %).  IF a precision's
move is the same order as the OF gap, then "reproducing the archived numbers at
that precision" is itself not a well-posed claim; if it is far below, the archived
numbers' precision component is negligible and the gap belongs to physical
calibres -- which is exactly what this round is meant to answer.

Run (repo root; one leg per process, serial):

    $env:PYTHONPATH='src'
    .venv/Scripts/python.exe scripts/experiments/ax_precision_sensitivity.py \
        --config configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml \
        --precisions f32 f64 f16 --seconds 400 --tag prec400

GBK discipline: every print is ASCII (Windows native console is gbk).
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# before taichi / numpy import (repo convention)
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

REPO = Path(__file__).resolve().parents[2]

_CHILD = r'''
import io, json, os, sys, time
sys.path.insert(0, "src")
import taichi as ti

# ---- 1. widen the precision whitelist so f16 passes the loader -------------
import LBM.util.flag as flag
_WIDE_F32 = ("f32", "float32", "single", "f16", "float16", "half")
_WIDE_F64 = ("f64", "double", "float64")
flag.PRECISION_F32 = _WIDE_F32
flag.PRECISION_TYPES = _WIDE_F32 + _WIDE_F64
_orig_norm = flag.normalize_precision
def _norm(value):
    t = str(value).strip().lower()
    if t in ("f16", "float16", "half"):
        return "f16"
    return _orig_norm(value)
flag.normalize_precision = _norm

import LBM.config._config_loader as CL
CL.normalize_precision = _norm

# ---- 2. wrap ti.init so the env var overrides default_fp -------------------
_WANT = os.environ["LBM_FORCE_PRECISION"]
_DT = {"f64": ti.f64, "f32": ti.f32, "f16": ti.f16}.get(_WANT)
if _DT is None:
    raise SystemExit("unsupported precision %r" % _WANT)
_real_init = ti.init
def _init(*a, **kw):
    # Force the env-var precision regardless of what the loader asks for.
    kw["default_fp"] = _DT
    return _real_init(*a, **kw)
ti.init = _init

# ---- 3. init here, then probe the ACTUAL precision the solver runs at ----
#    (the loader will call ti.init again; ti.reset + re-init is the supported
#     path, and the offline cache is keyed by precision so this is not a
#    "warm the cache with the wrong dtype" false experiment -- verified by the
#     probe value differing between f32 and f64 below.)
import numpy as np
ti.init(arch=ti.cpu, default_fp=_DT, offline_cache=True)
_p = ti.field(dtype=float, shape=())
_p[None] = 1.0 / 3.0
_probe = float(_p[None])
_probe_dtype = str(_p.dtype)

import logging
logging.basicConfig(level=logging.INFO, format="%(message)s")

import yaml
from LBM.app import run_case

# Loud, named failures for a missing env var: a bare KeyError here reads as a
# solver bug and costs a debugging round (it did, once, in this instrument).
_REQUIRED_ENV = ("LBM_PREC_CONFIG", "LBM_PREC_OUT", "LBM_PREC_SECONDS")
_missing = [k for k in _REQUIRED_ENV if k not in os.environ]
if _missing:
    raise SystemExit("child: missing env var(s) %s -- set them all" % _missing)

cfg_path = os.environ["LBM_PREC_CONFIG"]
with open(cfg_path, encoding="utf-8") as fh:
    raw = yaml.safe_load(fh)

out_root = os.environ["LBM_PREC_OUT"]
raw.setdefault("sampling", {})
raw["sampling"]["output_dir"] = os.path.join(out_root, "sampling")
raw["sampling"]["clear"] = True
raw["sampling"]["interval"] = float(os.environ.get("LBM_PREC_SAMPLE_EVERY", "5.0"))
raw.setdefault("outputControl", {})
raw["outputControl"]["vtk"] = {"enabled": False}
raw["outputControl"]["checkpoint"] = {"enabled": False}

t0 = time.time()
try:
    # production mode: verify mode runs NO sampling (runner._run_verify is
    # "lightweight diagnostics, no VTK/checkpoint/sampling"), so the anchors
    # this instrument exists to read would simply not exist.  Verify also caps
    # at 10000 steps.  endTime controls the window; vtk/checkpoint are disabled.
    raw.setdefault("timeControl", {})["endTime"] = float(os.environ["LBM_PREC_SECONDS"])
    lb = run_case(raw, steps=None, mode="production")
    ok = True
    err = ""
except Exception as e:            # noqa: BLE001
    lb = None
    ok = False
    err = "%s: %s" % (type(e).__name__, str(e)[:300])
wall = time.time() - t0

res = {
    "precision": _WANT,
    "probe_third": _probe,
    "probe_dtype": _probe_dtype,
    "ok": ok,
    "error": err,
    "build_wall_s": wall,
    "sampling": os.path.join(out_root, "sampling"),
}
if ok and lb is not None:
    # LBM2DAxialSolver exposes raw fields directly (rho, v, TF_S, TS_S, solid);
    # TF/TS are thin wrappers over the *_S arrays (see _core.py:84, 1133, 1153).
    try:
        rho = lb.rho.to_numpy()
        v = lb.v.to_numpy()
        res["finite"] = bool(np.all(np.isfinite(rho)) and np.all(np.isfinite(v)))
        res["rho_min"] = float(np.nanmin(rho)); res["rho_max"] = float(np.nanmax(rho))
        res["v_max"] = float(np.nanmax(np.linalg.norm(v, axis=-1)))
    except Exception as e:            # noqa: BLE001
        res["finite"] = None
        res["read_err"] = "%s: %s" % (type(e).__name__, str(e)[:200])
    try:
        ts = lb.TS_S.to_numpy()
        tf = lb.TF_S.to_numpy()
        # normalised S -> physical K through the solver's own map
        vref, vsc = lb.TS_v_ref, lb.TS_v_scale
        res["TS_center_peak"] = float(vref + np.nanmax(ts[:, 0]) * vsc)
        res["TS_center_final"] = float(vref + ts[-1, 0] * vsc)
        res["TS_field_max"] = float(vref + np.nanmax(ts) * vsc)
        res["TF_field_max"] = float(lb.TF_v_ref + np.nanmax(tf) * lb.TF_v_scale)
    except Exception as e:            # noqa: BLE001
        res["T_err"] = "%s: %s" % (type(e).__name__, str(e)[:200])

print("PYLBM_PREC_RESULT " + json.dumps(res))
'''


def _read_series(sampling_dir: Path, stem: str):
    """Return (times, values) read from a sampling CSV.

    The first column is PHYSICAL TIME in seconds, not a row index -- reading te
    off the row index instead of the time column understates every te by the
    sampling interval (this instrument did exactly that once: it reported
    te10 = 68 for a leg whose archived te10 is 402.25 s, and 68 was really
    t = 340 s).
    """
    hits = sorted(sampling_dir.glob(f"{stem}*.csv"))
    if not hits:
        return None, None
    body = "\n".join(
        ln for ln in hits[0].read_text(encoding="utf-8-sig").splitlines()
        if not ln.startswith("#")
    )
    rows = list(csv.DictReader(io.StringIO(body)))
    keys = list(rows[0].keys()) if rows else []
    if len(keys) < 2:
        return None, None
    t_key, val_key = keys[0], keys[1]
    times, out = [], []
    for r in rows:
        try:
            times.append(float(r[t_key]))
        except (TypeError, ValueError):
            times.append(float("nan"))
        try:
            out.append(float(r[val_key]))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return times, out


def _read_anchors(sampling_dir: Path) -> dict:
    out = {}

    def series(key, stem):
        t, v = _read_series(sampling_dir, stem)
        out[key] = v
        out[key + "_t"] = t
        return t, v

    # terminal global integrals
    for key, stem in [
        ("wood", "wood_S_global_integral"),
        ("char", "char_S_global_integral"),
        ("intermediate", "intermediate_S_global_integral"),
        ("tar", "tar_S_global_integral"),
        ("syngas", "syngas_S_global_integral"),
    ]:
        series(key, stem)
    # cumulative outlet flux (species that actually left)
    for key, stem in [
        ("tar_out", "tar_outlet"),
        ("syngas_out", "syngas_outlet"),
    ]:
        t, v = series(key, stem)
        fin = [x for x in (v or []) if x == x]
        out[key + "_cum"] = fin[-1] if fin else None
    # point probes -- these are the paper's own criteria (centre / surface)
    for key, stem in [
        ("TS_center", "TS_center"),
        ("TF_center", "TF_center"),
        ("TS_surface", "TS_surface"),
        ("TF_surface", "TF_surface"),
        ("wood_center", "wood_center"),
        ("inter_center", "inter_center"),
        ("char_center", "char_center"),
    ]:
        t, v = series(key, stem)
        fin = [x for x in (v or []) if x == x]
        out[key + "_peak"] = max(fin) if fin else None
        out[key + "_final"] = fin[-1] if fin else None

    # te: PHYSICAL TIME at which wood has fallen to p*m0, by LINEAR
    # INTERPOLATION between the bracketing samples.
    #
    # The interpolation is not cosmetic: on this leg wood loses roughly half
    # its remaining mass every 5 s near te10, so taking the first SAMPLE at or
    # below the threshold overshoots by ~3 s (te10 340.0 vs 337.2) and the
    # numbers stop being comparable with the archived anchors, which are
    # extracted by ax_thermochem_leg_matrix.py::anchors_from -- which does
    # interpolate.  That script is the registered convention; this follows it.
    wt = out.get("wood_t") or []
    w = out.get("wood") or []
    m0 = w[0] if w else None
    out["m0"] = m0
    out["t_final"] = wt[-1] if wt else None
    for frac, name in [(0.10, "te10"), (0.50, "te50"), (0.90, "te90")]:
        t = None
        if m0 and w and len(wt) == len(w):
            thr = frac * m0
            for k in range(len(w)):
                if w[k] == w[k] and w[k] <= thr:
                    if k == 0:
                        t = float(wt[0])
                    else:
                        v0, v1 = w[k - 1], w[k]
                        alpha = ((v0 - thr) / (v0 - v1)) if v0 != v1 else 1.0
                        t = float(wt[k - 1] + alpha * (wt[k] - wt[k - 1]))
                    break
        out[name] = t
    for k in ("char", "intermediate", "tar", "syngas"):
        v = out.get(k)
        out[k + "_final"] = (v[-1] if v else None)
    return out


# The archived production run's own anchors, used to CALIBRATE this reader.
# If _read_anchors is ever off by a convention again, these catch it.
ARCHIVED_688 = {
    "te90_s": 140.80,
    "te50_s": 273.21,
    "te10_s": 402.25,
    "m0_wood_initial": 5.405555e-03,
    "TS_center_peak_K": 696.14,
}


def selfcheck_against_archive(sampling_dir: Path, tol_frac: float = 0.02) -> dict:
    """Re-read a sampling dir and compare against the archived anchors.

    This exists because the first version of this instrument read te off the
    ROW INDEX instead of the time column and reported te10 = 68 for a leg whose
    archived te10 is 402.25 s -- a silent, order-of-magnitude wrong criterion
    that still produced a tidy comparison table.  The calibration is therefore
    part of the instrument, not something a reader is trusted to do.
    """
    a = _read_anchors(sampling_dir)
    rep = {"t_final": a.get("t_final")}
    for key, want in ARCHIVED_688.items():
        if key == "m0_wood_initial":
            got = a.get("m0")
        else:
            got = a.get(key[:-2]) if key.endswith("_s") else a.get("TS_center_peak")
        rep[key] = {"got": got, "want": want}
        if got is not None:
            rep[key]["rel"] = (got - want) / want
    return rep


def _run_leg(cfg: Path, prec: str, seconds: float, out_root: Path,
             sample_every: float) -> dict:
    out_root.mkdir(parents=True, exist_ok=True)
    child = REPO / "_tmp_prec_child.py"
    child.write_text(_CHILD, encoding="utf-8")
    env = dict(os.environ)
    env.update({
        "PYTHONPATH": "src",
        "PYTHONIOENCODING": "utf-8",
        "LBM_FORCE_PRECISION": prec,
        "LBM_PREC_CONFIG": str(cfg),
        "LBM_PREC_SECONDS": str(seconds),
        "LBM_PREC_OUT": str(out_root),
        "LBM_PREC_SAMPLE_EVERY": str(sample_every),
    })
    t0 = time.time()
    p = subprocess.run(
        [sys.executable, str(child)],
        cwd=str(REPO), env=env, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=14400,
    )
    wall = time.time() - t0
    res = None
    for ln in (p.stdout or "").splitlines():
        if ln.startswith("PYLBM_PREC_RESULT "):
            res = json.loads(ln[len("PYLBM_PREC_RESULT "):])
    if res is None:
        res = {"precision": prec, "ok": False,
               "error": "no result line; stderr tail: "
                        + (p.stderr or "")[-500:]}
    res["wall_s"] = wall
    res["returncode"] = p.returncode
    smp = Path(res.get("sampling") or (out_root / "sampling"))
    if smp.is_dir():
        res["anchors"] = _read_anchors(smp)
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description="precision sensitivity of the ax pyrolysis leg")
    ap.add_argument("--config", required=True)
    ap.add_argument("--precisions", nargs="+", default=["f32", "f64", "f16"])
    ap.add_argument("--seconds", type=float, default=400.0)
    ap.add_argument("--dt", type=float, default=5.0e-3)
    ap.add_argument("--sample-every", type=float, default=5.0)
    ap.add_argument("--tag", default="prec")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = Path(args.config).resolve()
    seconds = float(args.seconds)
    root = Path(args.out) if args.out else REPO / "_tmp" / ("prec_" + args.tag)
    root.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print("ax precision sensitivity: f32 / f64 / f16 on one config")
    print("=" * 78)
    print("config      : %s" % cfg)
    print("window      : %g s @ DT=%g (== %d lattice steps)" % (
        seconds, args.dt, int(round(seconds / args.dt))))
    print("out root    : %s" % root)
    print()

    legs = {}
    for prec in args.precisions:
        print("--- %s ---" % prec, flush=True)
        out_root = root / prec
        try:
            r = _run_leg(cfg, prec, seconds, out_root, args.sample_every)
        except subprocess.TimeoutExpired:
            r = {"precision": prec, "ok": False, "error": "TIMEOUT"}
        legs[prec] = r
        if r.get("ok"):
            a = r.get("anchors") or {}
            print("    ok    wall=%.1fs finite=%s 1/3=%r (%s)" % (
                r.get("wall_s", 0.0), r.get("finite"),
                r.get("probe_third"), r.get("probe_dtype")))
            print("    anchors te10=%s te50=%s te90=%s" % (
                a.get("te10"), a.get("te50"), a.get("te90")))
            print("            char_final=%s inter_final=%s m0=%s" % (
                a.get("char_final"), a.get("intermediate_final"), a.get("m0")))
            print("            TS_center_peak=%s TS_field_max=%s v_max=%s" % (
                r.get("TS_center_peak"), r.get("TS_field_max"), r.get("v_max")))
        else:
            print("    FAILED  %s" % str(r.get("error", ""))[:250])
        print(flush=True)

    base = None
    for cand in ("f64", "f32", "f16"):
        if cand in legs and legs[cand].get("ok"):
            base = cand
            break
    print("=" * 78)
    print("comparison vs %s" % base)
    print("=" * 78)
    if base is None:
        print("NO SUCCESSFUL LEG -- nothing to compare")
        return 1

    ba = legs[base].get("anchors") or {}
    labels = [
        ("te10", lambda d: d.get("te10")),
        ("te50", lambda d: d.get("te50")),
        ("te90", lambda d: d.get("te90")),
        ("char_final", lambda d: d.get("char_final")),
        ("inter_final", lambda d: d.get("intermediate_final")),
        ("TS_center_peak", lambda d: d.get("TS_center_peak")),
        ("TS_surface_peak", lambda d: d.get("TS_surface_peak")),
        ("wood_center_final", lambda d: d.get("wood_center_final")),
        ("char_center_peak", lambda d: d.get("char_center_peak")),
        ("tar_out_cum", lambda d: d.get("tar_out_cum")),
        ("syngas_out_cum", lambda d: d.get("syngas_out_cum")),
    ]
    for prec, r in legs.items():
        if not r.get("ok"):
            print("  %4s  FAILED %s" % (prec, str(r.get("error", ""))[:110]))
            continue
        a = r.get("anchors") or {}
        for label, get in labels:
            v = get(a)
            b = get(ba)
            if v is None or b is None or b == 0:
                print("  %4s  %-14s n/a" % (prec, label))
                continue
            print("  %4s  %-14s %.6g vs %.6g  %+.3f%%" % (
                prec, label, v, b, (v - b) / b * 100.0))

    print()
    print("field-level precision probe (1/3 read back through default_fp):")
    for prec, r in legs.items():
        if r.get("ok"):
            print("  %4s  probe_third=%r  field dtype=%s" % (
                prec, r.get("probe_third"), r.get("probe_dtype")))

    out_json = root / "precision_sensitivity.json"
    out_json.write_text(json.dumps(legs, indent=2, default=str), encoding="utf-8")
    print()
    print("raw json -> %s" % out_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

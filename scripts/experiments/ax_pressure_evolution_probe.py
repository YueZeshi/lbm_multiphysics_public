"""ax pressure-evolution (``basic.pressureEvolution``) production-leg probe.

Role:
    Run ONE real axisymmetric pyrolysis case (default
    ``configs/ax688_proj_on_probe.yaml``) for N steps with the explicit p / rho_g
    ledger armed or not, and dump the thermodynamic + carrier diagnostics to JSON
    so two arms can be compared: the absolute pressure ``p_abs``, the solved gas
    density ``rho_g``, the lattice carrier ``rho`` (p_abs = P0 + k(rho-1), the
    affine map, k = rho_ref u_ref^2/3), the velocity, and the affine residual
    ``max|p_abs - (P0 + k(rho-1))|`` [Pa] (0 means the published pressure IS the
    lattice carrier's affine image; a drift means the two books have separated,
    which is exactly the quantity the volume projection was invented to hide).

Callers:
    Ad hoc (``python scripts/experiments/ax_pressure_evolution_probe.py run ...``);
    readings in ````.
    Not a pytest gate -- the gates for the mechanism are
    ``tests/axisym/test_ax_pressure_evolution.py``; this script answers "does the
    real leg stay finite and does the split stay consistent", which is a
    verification-set question, not a unit-test one.

IMPORTANT (R60): one solver per process -- build the two arms as two invocations
and use the ``compare`` subcommand, never a loop in one process (two Taichi
solvers in one process crash the runtime with 0xC0000005).

Usage::

    python scripts/experiments/ax_pressure_evolution_probe.py run <config> <steps> \
        --pressure-evolution on|off <out.json>
    python scripts/experiments/ax_pressure_evolution_probe.py compare <a.json> <b.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

DIAG_FIELDS = ("TF_S", "TS_S", "rho", "v", "v_raw", "drho", "solid",
               "_p_abs", "_p_rho_g")
HASH_FIELDS = ("TF_S", "TS_S", "rho", "v", "v_raw", "drho", "G_buffer")
SCALARS = ("t", "max_v")


def _patch(cfg, steps, pressure, source_momentum=True, hot_ic=0.0, t_ref=300.0):
    cfg.setdefault("timeControl", {})["steps"] = steps
    dt = float(cfg["timeControl"].get("DT", 1.0))
    cfg["timeControl"]["endTime"] = steps * dt
    basic = cfg.setdefault("basic", {})
    if pressure == "on":
        basic["pressureEvolution"] = True
        basic["pressureSourceMomentum"] = bool(source_momentum)
        basic.pop("pyroVolumeProjection", None)
    else:
        basic["pressureEvolution"] = False
        basic.pop("pressureSourceMomentum", None)
    # No I/O: this probe only reads the field state at the last step.
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e12
    out.setdefault("checkpoint", {})["enabled"] = False
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1.0e12
    basic["name"] = f"{basic.get('name', 'case')}_pres_{pressure}"
    # The ledger solves an ABSOLUTE pressure, so the case must declare the gas
    # state.  Most CURRENT configs carry the physical-density channel through
    # `flowProperties.gasState`; the ones that predate it (or drop it as a
    # normalisation-only caliber) get the declaration injected HERE, in both
    # arms, so the only difference between the arms stays the pressure ledger.
    if hot_ic > 0.0:
        # Sensitivity knob: the 688 K Park leg is cold-started at 305 K, so in the
        # first seconds there is no devolatilization at all (drho ~ 1e-12) and the
        # source half of the ledger is untested.  Stamping the IC temperature
        # turns the source on from step 0; it is a PROBE, not a physical leg.
        th = cfg.setdefault("initialCondition", {}).setdefault("thermal", {})
        for key in ("T", "TF", "TS"):
            th[key] = float(hot_ic)
        print(f"[probe] hot start: initialCondition.thermal T/TF/TS = {hot_ic} K")
    # The ledger publishes an ABSOLUTE pressure through the AFFINE map
    # p = P0 + k(rho-1), whose slope k = rho_ref u_ref^2/3 needs the reference
    # temperature at which rho = 1 IS the gas at (P0, T_ref).  Declare it here so
    # both arms carry the same unit book; the only difference between the arms
    # stays the ledger itself.
    flow = cfg.setdefault("flowProperties", {})
    gas = flow.get("gasState") or {}
    if "referenceTemperature" not in gas:
        gas["referenceTemperature"] = float(t_ref)
        flow["gasState"] = gas
        print(f"[probe] injected flowProperties.gasState.referenceTemperature = {t_ref} K")
    if not gas.get("referencePressure"):
        gas["referencePressure"] = 101325.0
        flow["gasState"] = gas
        print("[probe] injected flowProperties.gasState.referencePressure = 101325 Pa")
    return cfg


def _run(config, steps, pressure, out_path, source_momentum=True, mode="verify",
         hot_ic=0.0, t_ref=300.0):
    from LBM.app import run_case  # local import: keeps --help free of Taichi init
    from LBM.config import load_config

    cfg = _patch(load_config(config), steps, pressure, source_momentum, hot_ic,
                 t_ref)
    lb = run_case(cfg, steps=steps, mode=mode)

    diag = {}
    for name in DIAG_FIELDS:
        field = getattr(lb, name, None)
        if field is None:
            continue
        arr = np.asarray(field.to_numpy(), dtype=np.float64)
        diag[name] = {
            "shape": list(arr.shape),
            "finite": bool(np.all(np.isfinite(arr))),
            "min": float(arr.min()), "max": float(arr.max()),
            "sum": float(arr.sum()),
            "n_nonzero": int(np.count_nonzero(arr)),
        }

    summary = {}
    if hasattr(lb, "pressure_summary"):
        summary = lb.pressure_summary()

    # Consistency of the two books: the published p_abs must be the affine image
    # of the lattice carrier, p_abs = P0 + k(rho-1) with k = rho_ref u_ref^2/3
    # (rho_ref = P0/(R T_ref), u_ref = dx/dt).  The residual is in Pa; 0 means the
    # split is consistent, a drift means the pressure book and the lattice book
    # have separated -- exactly what the volume projection used to hide.
    p0 = float(cfg.get("flowProperties", {}).get("gasState", {})
               .get("referencePressure", 0.0) or 0.0)
    g = cfg.get("flowProperties", {}).get("gasState", {})
    res = {}
    if p0 > 0.0 and "_p_abs" in diag and "rho" in diag and g.get("referenceTemperature"):
        p_abs = np.asarray(lb._p_abs.to_numpy(), dtype=np.float64)
        rho = np.asarray(lb.rho.to_numpy(), dtype=np.float64)
        r_mix = float(getattr(lb, "_gas_R", 0.0) or 0.0)
        t_ref = float(g["referenceTemperature"])
        dx = float(lb.dx)
        dt = float(lb.dt)
        if r_mix > 0.0 and t_ref > 0.0 and dt > 0.0:
            k_aff = (p0 / (r_mix * t_ref)) * (dx / dt) ** 2 / 3.0
            resid = np.abs(p_abs - (p0 + k_aff * (rho - 1.0)))
            res = {"k_pa_per_lu": float(k_aff),
                   "max_abs_pa": float(resid.max()),
                   "max_rel": float((resid / p0).max()),
                   "n": int(resid.size)}

    hasher = hashlib.sha256()
    for name in HASH_FIELDS:
        field = getattr(lb, name, None)
        if field is None:
            continue
        arr = np.ascontiguousarray(np.asarray(field.to_numpy(), dtype=np.float64))
        hasher.update(name.encode())
        hasher.update(str(arr.shape).encode())
        hasher.update(arr.tobytes())

    scalars = {}
    for name in SCALARS:
        field = getattr(lb, name, None)
        if field is None:
            continue
        try:
            scalars[name] = float(np.asarray(field.to_numpy()).ravel()[0])
        except Exception:  # noqa: BLE001 - a diagnostic must never mask the run result
            pass

    # ── hotspot diagnosis: WHERE the divergence/pressure blow-up starts ──────
    hotspot = {}
    for nm, key in (("_p_div", "div"), ("_p_abs", "p")):
        fld = getattr(lb, nm, None)
        if fld is None:
            continue
        arr = np.abs(np.asarray(fld.to_numpy(), dtype=np.float64))
        k = int(np.argmax(arr))
        i, j = np.unravel_index(k, arr.shape)
        solid = np.asarray(lb.solid.to_numpy(), dtype=np.float64)
        v = np.asarray(lb.v.to_numpy(), dtype=np.float64)
        hotspot[key] = {
            "i": int(i), "j": int(j), "value": float(arr[i, j]),
            "solid": float(solid[i, j]), "v": [float(x) for x in v[i, j]],
            "solid_frac_ge_1": float((solid >= 1.0).mean()),
        }
    payload = {
        "config": str(config), "steps": steps, "pressure": pressure,
        "scalars": scalars, "pressure_summary": summary,
        "affine_residual": res, "diag": diag,
        "field_sha256": hasher.hexdigest(), "hotspot": hotspot,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    print(f"pressure={pressure} steps={steps} t={scalars.get('t')} "
          f"max_v={scalars.get('max_v')}")
    print("pressure_summary:", json.dumps(summary))
    print("hotspot:", json.dumps(hotspot))
    print("affine residual p_abs-(P0+k(rho-1)) [Pa]:", json.dumps(res))
    for name, row in diag.items():
        print(f"  {name:<9} min={row['min']:.6g} max={row['max']:.6g} "
              f"sum={row['sum']:.6g} nz={row['n_nonzero']} "
              f"finite={row['finite']}")
    bad = [name for name, row in diag.items() if not row["finite"]]
    print("NONFINITE:", bad if bad else "none")
    print("field_sha256:", payload["field_sha256"])
    print("wrote", out_path)
    return 0 if not bad else 1


def _compare(a_path, b_path):
    with open(a_path, encoding="utf-8") as fh:
        a = json.load(fh)
    with open(b_path, encoding="utf-8") as fh:
        b = json.load(fh)
    print(f"A: pressure={a['pressure']} steps={a['steps']} t={a['scalars'].get('t')}")
    print(f"B: pressure={b['pressure']} steps={b['steps']} t={b['scalars'].get('t')}")
    keys = ["rho", "v", "TF_S", "TS_S", "drho"]
    print(f"{'field':<8}{'max_A':>14}{'max_B':>14}{'rel_diff':>12}")
    for k in keys:
        ra, rb = a["diag"].get(k), b["diag"].get(k)
        if ra is None or rb is None:
            continue
        denom = max(abs(ra["max"]), 1e-30)
        print(f"{k:<8}{ra['max']:>14.6g}{rb['max']:>14.6g}"
              f"{(rb['max'] - ra['max']) / denom:>12.3%}")
    sa, sb = a.get("pressure_summary") or {}, b.get("pressure_summary") or {}
    if sa.get("enabled") or sb.get("enabled"):
        print("pressure_summary A:", json.dumps(sa))
        print("pressure_summary B:", json.dumps(sb))
    print("affine residual A:", json.dumps(a.get("affine_residual")))
    print("affine residual B:", json.dumps(b.get("affine_residual")))
    same = a["field_sha256"] == b["field_sha256"]
    print("field_sha256:", a["field_sha256"][:16], "|", b["field_sha256"][:16])
    print("VERDICT:", "BIT-IDENTICAL" if same else "DIFFERENT")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run one arm for N steps, dump diagnostics")
    run_p.add_argument("config")
    run_p.add_argument("steps", type=int)
    run_p.add_argument("--pressure-evolution", choices=("on", "off"), default="on")
    run_p.add_argument("--source-momentum", choices=("on", "off"), default="on")
    run_p.add_argument("--mode", choices=("verify", "run"), default="verify")
    run_p.add_argument("--hot-ic", type=float, default=0.0)
    run_p.add_argument("--t-ref", type=float, default=300.0,
                       help="gasState.referenceTemperature [K] (affine map anchor)")
    run_p.add_argument("out")

    cmp_p = sub.add_parser("compare", help="compare two arms")
    cmp_p.add_argument("a")
    cmp_p.add_argument("b")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.config, args.steps, args.pressure_evolution, args.out,
                    args.source_momentum == "on", args.mode,
                    args.hot_ic, args.t_ref)
    return _compare(args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())

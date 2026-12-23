"""Ax pyrolysis end-to-end smoke for the ``flowProperties.eos`` rename .

Role: run ONE real axisymmetric pyrolysis case for N verify steps and dump the
physical-field diagnostics + a SHA-256 over those fields, so two runs can be
compared bit-for-bit.  Used to prove that renaming the YAML spelling
``ideal_gas`` -> ``compressible`` (canonical; ``ideal_gas`` stays an accepted
legacy alias of the SAME ``FLUID_STATE_EQUATION`` member) changes no trajectory.

Callers: ad hoc (``python scripts/experiments/ax_pyro_eos_smoke.py …``); readings
recorded in ``docs/devlog//.md`` (entry
``#e--2``, "ax 热解 A/B" section).  Not a pytest gate: the gates
for the rename are ``tests/axisym/test_ax_format_hygiene.py`` and
``tests/core/test_flags.py``; the periodic gates for the pyrolysis physics are
``tests/axisym/test_ax_pyro_mass_source.py`` (slow).

IMPORTANT (R60): one solver per process.  Building two Taichi solvers in a single
process crashes the runtime (0xC0000005), so the A/B comparison must be two
invocations + ``--compare``, not a loop.

Usage::

    python scripts/experiments/ax_pyro_eos_smoke.py run <config> <steps> <out.json> \
        [--eos compressible|ideal_gas]
    python scripts/experiments/ax_pyro_eos_smoke.py compare <a.json> <b.json>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

import numpy as np

DIAG_FIELDS = ("TS_S", "TF_S", "rhos", "rho", "v", "drho", "solid", "T_ts_dbg", "T_tf_dbg")
HASH_FIELDS = ("TS_S", "TF_S", "rhos", "rho", "v", "v_raw", "drho", "solid",
               "T_ts_dbg", "T_tf_dbg", "G_buffer")
SCALAR_FIELDS = ("t", "max_v", "chem_subcycle_interval")


def _run(config, steps, out_path, eos_override):
    from LBM.app import run_case  # local import: keeps --help free of Taichi init
    from LBM.config import load_config

    cfg = load_config(config)
    if eos_override is not None:
        cfg.setdefault("flowProperties", {})["eos"] = eos_override
    cfg.setdefault("timeControl", {})["steps"] = steps

    lb = run_case(cfg, steps=steps, mode="verify")

    diag = {}
    for name in DIAG_FIELDS:
        field = getattr(lb, name, None)
        if field is None:
            continue
        arr = np.asarray(field.to_numpy(), dtype=np.float64)
        diag[name] = {
            "shape": list(arr.shape),
            "finite": bool(np.all(np.isfinite(arr))),
            "min": float(np.min(arr)),
            "max": float(np.max(arr)),
            "sum": float(np.sum(arr)),
            "n_nonzero": int(np.count_nonzero(arr)),
        }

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
    for name in SCALAR_FIELDS:
        field = getattr(lb, name, None)
        if field is None:
            continue
        try:
            scalars[name] = float(np.asarray(field.to_numpy()).ravel()[0])
        except Exception:  # noqa: BLE001 - a diagnostic must never mask the run result
            pass

    eos_flag = getattr(lb, "eos", None)
    payload = {
        "config": str(config),
        "steps": steps,
        "eos_requested": eos_override if eos_override is not None
        else cfg.get("flowProperties", {}).get("eos"),
        "eos_flag": str(eos_flag),
        "eos_value": int(eos_flag) if eos_flag is not None else None,
        "scalars": scalars,
        "diag": diag,
        "field_sha256": hasher.hexdigest(),
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)

    print(f"eos_requested={payload['eos_requested']!r} -> "
          f"{payload['eos_flag']}({payload['eos_value']}) steps={steps}")
    print("scalars:", json.dumps(scalars))
    for name, row in diag.items():
        print(f"  {name:<9} shape={row['shape']} finite={row['finite']} "
              f"min={row['min']:.6g} max={row['max']:.6g} sum={row['sum']:.6g} "
              f"nz={row['n_nonzero']}")
    print("field_sha256:", payload["field_sha256"])
    bad = [name for name, row in diag.items() if not row["finite"]]
    print("NONFINITE:", bad if bad else "none")
    print("wrote", out_path)
    return 0 if not bad else 1


def _compare(a_path, b_path):
    with open(a_path, encoding="utf-8") as fh:
        a = json.load(fh)
    with open(b_path, encoding="utf-8") as fh:
        b = json.load(fh)
    print(f"A: eos_requested={a['eos_requested']!r} -> {a['eos_flag']}({a['eos_value']}) "
          f"steps={a['steps']} t={a['scalars'].get('t')}")
    print(f"B: eos_requested={b['eos_requested']!r} -> {b['eos_flag']}({b['eos_value']}) "
          f"steps={b['steps']} t={b['scalars'].get('t')}")
    same = a["field_sha256"] == b["field_sha256"] and a["eos_value"] == b["eos_value"]
    print("field_sha256:", a["field_sha256"][:16], "|", b["field_sha256"][:16])
    for name in DIAG_FIELDS:
        ra, rb = a["diag"].get(name), b["diag"].get(name)
        if ra is None or rb is None:
            continue
        print(f"  {name:<9} same={ra == rb} sum={ra['sum']:.6g} max={ra['max']:.6g}")
    print("VERDICT:", "BIT-IDENTICAL" if same else "DIFFERENT")
    return 0 if same else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_p = sub.add_parser("run", help="run one case for N verify steps, dump diagnostics")
    run_p.add_argument("config")
    run_p.add_argument("steps", type=int)
    run_p.add_argument("out")
    run_p.add_argument("--eos", default=None,
                       help="override flowProperties.eos (e.g. legacy 'ideal_gas')")

    cmp_p = sub.add_parser("compare", help="compare two diagnostics JSONs bit-for-bit")
    cmp_p.add_argument("a")
    cmp_p.add_argument("b")

    args = parser.parse_args(argv)
    if args.command == "run":
        return _run(args.config, args.steps, args.out, args.eos)
    return _compare(args.a, args.b)


if __name__ == "__main__":
    sys.exit(main())

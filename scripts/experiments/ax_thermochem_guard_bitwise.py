#!/usr/bin/env python
"""Bit-level A/B for the guarded funds clamp on a REAL thermochemistry leg.

The fixture probe (`ax_thermochem_clamp_ab.py tsrect`) shows the guard changes
behaviour on a degenerate (sub-Trange) state.  That is only half the contract:
on healthy fields the guard must be INVISIBLE, because every archived ax number
is measured on the unguarded statement sequence.  AGENTS is explicit that this
kind of edit cannot be assumed neutral — "加了零值的算术也等价"在 f32+LLVM 下是错的,
and the `wall_pair_probe` precedent says a production-kernel statement-sequence
change moves the whole field by ulps.

So: same config, same steps, two trees, SHA256 of every evolved field.
Run with PYTHONPATH pointing at each tree; compare the two JSON files.

    git archive HEAD src | tar -x -C _tmp/ab_head
    ... patch _tmp/ab_guard/src/LBM/LBM_ax/_step_sources.py ...
    PYTHONPATH=_tmp/ab_head/src  python scripts/experiments/ax_thermochem_guard_bitwise.py
    PYTHONPATH=_tmp/ab_guard/src python scripts/experiments/ax_thermochem_guard_bitwise.py
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"
STEPS = int(os.environ.get("AB_STEPS", "1200"))


def _set_deep(d: dict, dotted: str, value) -> None:
    """`a.b.c=v` into a nested dict, creating leaves; v parsed as YAML scalar."""
    import yaml

    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(value) if isinstance(value, str) else value



def _sha(arr) -> str:
    return hashlib.sha256(arr.tobytes()).hexdigest()[:16]


def main() -> int:
    import argparse

    import numpy as np  # noqa: F401
    import yaml

    from LBM.app import run_case

    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--set", dest="overrides", action="append", default=[],
                    help="dotted.key=value, repeatable (e.g. --set thermalPropertiesFluid.conductivity.value=0.5)")
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else CFG
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for ov in args.overrides:
        k, _, v = ov.partition("=")
        _set_deep(cfg, k.strip(), v.strip())
        print(f"override {k} = {v}")
    steps = args.steps
    # verify mode: diagnostics only, no VTK/sampling writes into the repo
    s = run_case(cfg, steps=steps, mode="verify")

    fields = {
        "rho": s.rho.to_numpy(),
        "v": s.v.to_numpy(),
        "TF_S": s.TF_S.to_numpy(),
        "TS_S": s.TS_S.to_numpy(),
    }
    for k, sp in enumerate(getattr(s, "sp_S", []) or []):
        fields[f"sp_S[{k}]"] = sp.to_numpy()
    for k, sp in enumerate(getattr(s, "sp_FIX_S", []) or []):
        fields[f"sp_FIX_S[{k}]"] = sp.to_numpy()

    out = {"tree": str(__import__("LBM").__file__), "steps": steps,
           "config": cfg_path.name, "overrides": args.overrides,
           "sha": {}, "活性自检": {}}
    for name, arr in fields.items():
        out["sha"][name] = _sha(arr)
        out["活性自检"][name] = {
            "finite": bool(np.all(np.isfinite(arr))),
            "abs_sum": float(np.abs(arr).sum()),
        }
    # activity: the leg must actually have evolved, or identical hashes are
    # vacuous (AGENTS: 活性指标要先过)
    out["活性自检"]["TF_S_range"] = [float(s.TF_S.to_numpy().min()),
                                    float(s.TF_S.to_numpy().max())]
    out["活性自检"]["rho_range"] = [float(s.rho.to_numpy().min()),
                                    float(s.rho.to_numpy().max())]

    tag = args.tag or os.environ.get("AB_TAG", "head")
    path = ROOT / "_tmp" / f"guard_bitwise_{tag}.json"
    npz = ROOT / "_tmp" / f"guard_bitwise_{tag}.npz"
    path.parent.mkdir(exist_ok=True)
    # full fields, so a second process can compute the actual magnitude of the
    # difference — ulp drift and a real behavioural change look identical in
    # hashes and are trivially different in amplitude.
    np.savez_compressed(npz, **fields)
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2)[:1200])
    print(f"wrote {path}\nwrote {npz}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

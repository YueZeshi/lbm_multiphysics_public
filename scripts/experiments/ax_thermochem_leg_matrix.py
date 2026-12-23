#!/usr/bin/env python
"""Run a config-driven ax pyrolysis leg and print its benchmark anchors.

One instrument for the remaining single-variable physics questions of the clamp
audit — emissivity (Park Table 7 vs the 0.6 the family ships),
`porousEquilibriumSuperficial` (the 1/eps `_geq` form that 4a793db2 calls a
root-cause fix while every production leg still runs OFF), and the
`pyroMassSourceTCalib` volume caliber.  Each is a `--set` away, so a leg pair
differs by exactly one key and the anchors are comparable.

Everything goes through SimulationRunner (the physical clock is
`lb.tLattice * lb.dt`; the first attempt at this family of scripts stepped
`lb.step()` by hand and burned 79 % of the wood in what it labelled 1.8 s), and
all artefacts land under `_tmp` so no archived sampling directory is touched.

Anchors follow the family's registered convention (AGENTS /
``):
  te10 / te50   seconds when wood has burned 10 % / 50 % of its initial mass
  char_final    intermediate+char solid inventory at the end of the window [kg]
  TS_c_peak     maximum particle-centre solid temperature [K]
  outlet        cumulative tar+syngas outlet flux [kg] (export accounting)

    PYTHONPATH=src .venv/Scripts/python.exe \
        scripts/experiments/ax_thermochem_leg_matrix.py \
            --tag emis092 --seconds 360 \
            --set initialCondition.solid.particle.emissivity=0.92
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CFG = ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"


def _set_deep(d: dict, dotted: str, raw: str) -> None:
    keys = dotted.split(".")
    for k in keys[:-1]:
        d = d.setdefault(k, {})
    d[keys[-1]] = yaml.safe_load(raw)


def _col(rows, name):
    out = []
    for r in rows:
        v = r.get(name)
        try:
            out.append(float(v))
        except (TypeError, ValueError):
            out.append(np.nan)
    return np.asarray(out, dtype=float)


def anchors_from(sampling_dir: Path) -> dict:
    """Read the leg's own CSVs; one file per sampled series."""
    def series(stem):
        hits = sorted(sampling_dir.glob(f"{stem}*.csv"))
        if not hits:
            return None, None
        # The writer prepends a `#,"LBM simulation: ..."` banner line; feeding
        # that to DictReader makes "#" the header and shifts every column.
        import csv
        import io

        raw = hits[0].read_text(encoding="utf-8-sig").splitlines()
        body = "\n".join(ln for ln in raw if not ln.startswith("#"))
        rows = list(csv.DictReader(io.StringIO(body)))
        if not rows:
            return None, None
        cols = [k for k in rows[0] if k]
        tcol = next((c for c in cols if c.lower().startswith("t")), cols[0])
        vcol = next((c for c in cols if c != tcol), None)
        return _col(rows, tcol), _col(rows, vcol)

    t, wood = series("wood_S_global_integral")
    out: dict = {}
    if t is not None and wood is not None and np.isfinite(wood).any():
        m0 = float(wood[0])
        frac = wood / m0 if m0 > 0 else np.full_like(wood, np.nan)
        out["wood_m0_kg"] = m0
        for p in (10, 50, 90):
            # wood has FALLEN TO p % of m0 -- same read as OF's te_wood_0XX
            # columns and of ax_thermochem_leg_anchors.py.  The symmetric p=50
            # case is identical either way, which is how a 1-p/100 form here
            # reproduced the archived te50 while reporting the flagship's te10
            # as 156 s against its published 403 s.
            target = p / 100.0
            idx = np.where(frac <= target)[0]
            if idx.size:
                i = int(idx[0])
                if i == 0:
                    out[f"te{p}_s"] = float(t[0])
                else:
                    f0, f1 = frac[i - 1], frac[i]
                    w = (f0 - target) / (f0 - f1) if f0 != f1 else 1.0
                    out[f"te{p}_s"] = float(t[i - 1] + w * (t[i] - t[i - 1]))
            else:
                out[f"te{p}_s"] = None
    for name in ("char_S_global_integral", "intermediate_S_global_integral",
                 "tar_S_global_integral"):
        tt, vv = series(name)
        if vv is not None:
            out[f"{name.split('_')[0]}_final_kg"] = float(np.nanmax(vv))
    tt, ts_c = series("TS_center")
    if ts_c is not None:
        out["TS_center_peak_K"] = float(np.nanmax(ts_c))
    for name in ("tar_outlet", "syngas_outlet"):
        tt, vv = series(name)
        if vv is not None and np.isfinite(vv).any():
            # flux series [kg/s] -> cumulative by trapezoid over its own time axis
            out[f"{name}_cum_kg"] = float(np.trapezoid(np.nan_to_num(vv), tt))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seconds", type=float, default=360.0)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--sample-every", type=float, default=2.0)
    ap.add_argument("--set", dest="overrides", action="append", default=[])
    ap.add_argument("--out-root", default=None,
                    help="where vtk/sampling/json land. Defaults to <root>/_tmp. "
                         "Needed when that tree is not writable on this machine "
                         "(the repo's tmp family hit exactly that, see AGENTS "
                         "'pytest 临时目录搬家').")
    args = ap.parse_args()

    cfg_path = Path(args.config) if args.config else DEFAULT_CFG
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for ov in args.overrides:
        k, _, v = ov.partition("=")
        _set_deep(cfg, k.strip(), v.strip())
        print(f"override: {k} = {v}")

    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"] = {"startTime": 0, "endTime": args.seconds, "DT": dt}
    outc = cfg.setdefault("outputControl", {})
    out_root = Path(args.out_root) if args.out_root else (ROOT / "_tmp")
    out_root.mkdir(parents=True, exist_ok=True)
    outc["path"] = str(out_root / f"vtk_matrix_{args.tag}")
    # The writers read the PER-SECTION `path`, not `outputControl.path`: leaving
    # the config's own `vtk_ax688_*` values in place sent them to
    # `<root>/output/...`, which does not exist on this machine, and the VTK
    # writer's failure is an OSError from grid.save -- not a clean skip.
    outc["vtk"] = {"interval": 1e9, "path": str(out_root / f"vtk_matrix_{args.tag}")}
    outc["snapshot"] = {"interval": 1e9, "path": str(out_root / f"snap_{args.tag}")}
    outc["checkpoint"] = {"enabled": False,
                          "path": str(out_root / f"ckpt_{args.tag}")}
    smp = cfg.setdefault("sampling", {})
    smp["output_dir"] = str(out_root / f"sampling_matrix_{args.tag}")
    smp["interval"] = args.sample_every
    smp["clear"] = True
    cfg.setdefault("basic", {})["name"] = f"matrix_{args.tag}"

    import LBM
    from LBM.run.runner import SimulationRunner

    print(f"tree = {LBM.__file__}\nconfig = {cfg_path.name}  window = {args.seconds} s"
          f"  ({int(args.seconds / dt)} steps)")
    SimulationRunner(cfg, logging.getLogger(f"matrix:{args.tag}")).run(mode="production")

    res = {"tag": args.tag, "tree": LBM.__file__, "config": cfg_path.name,
           "overrides": args.overrides, "seconds": args.seconds,
           "sampling_dir": smp["output_dir"],
           "anchors": anchors_from(Path(smp["output_dir"]))}
    path = out_root / f"leg_{args.tag}.json"
    path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nanchors:")
    for k, v in res["anchors"].items():
        print(f"   {k:24s} = {v if not isinstance(v, float) else f'{v:.6g}'}")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""Which configs inherit a MATERIAL value from the library instead of declaring it?

The user ruling behind this: 「构造默认选用一些规整的数，不要用真实数据」.  A library
default may be neutral (1.0, 1e-5, 0.0); it may not be Zuk's wood conductivity or Park's
char heat capacity, because a case that forgets to declare a property then silently runs
someone else's material -- exactly how `TS_conductivity=0.20487` (= 0.341 x (1-0.6), the
688 K family's calibration) and `TS_capacity=1500` (= Zuk Table 6 char row) came to be
read by hundreds of legs.

This census answers the blast-radius question before anything is changed.  It does NOT
re-implement the loader's branch logic (a hand mirror would drift from the real gates):
it loads each config through the production path (`SimulationRunner._load_all()` +
`_load_initial()` + `init_simulation()`, no stepping) and reads the values **off the
solver fields the kernel reads** -- AGENTS' 「读内核而不是读代理」 rule.  A quantity counts
as AT RISK only when (a) the branch that consumes it is armed for that case, judging from
the model enums the loader itself resolved, and (b) the config declares no value for it.

Solvers accumulate Taichi runtime state (~9 per process is the documented crash limit),
so configs run in child processes, `--batch` per process.

    .venv/Scripts/python.exe scripts/experiments/property_inheritance_census.py
    ... --batch 4 --glob 'configs/**/*.yaml' [--json _tmp/inheritance.json]
"""
from __future__ import annotations

import argparse
import glob
import json
import logging
import os
import pathlib
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

ROOT = pathlib.Path(__file__).resolve().parents[2]

# Each row = (label, solver attribute to read, armed-branch predicate, declared-predicate).
# "Armed" is decided from the model enums the LOADER resolved (never from our own reading
# of the yaml shape), because that is what the kernel's ti.static dispatch actually takes:
# under capacity: mixture the scalar TS_capacity is not the value in play -- the per-phase
# table is, and that table (Zuk Table 6) is itself the library default at issue here.
CHECKS = (
    ("solid heat capacity, scalar (TS_capacity)", "TS_capacity",
     "cp_scalar", "declares_solid_cp_scalar", "value_solid_cp"),
    ("solid heat capacity, per-phase table (TS_species_cp)", "TS_species_cp",
     "cp_mixture", "declares_solid_cp_table", "value_solid_cp_table"),
    ("solid conductivity, scalar (TS_conductivity)", "TS_conductivity",
     "k_scalar", "declares_solid_k_scalar", "value_solid_k"),
    ("solid conductivity, per-phase table (TS_species_cond)", "TS_species_cond",
     "k_mixture", "declares_solid_k_table", "value_solid_k_table"),
    ("fluid conductivity, scalar (TF_conductivity)", "TF_conductivity",
     "k_fluid", "declares_fluid_k", "value_fluid_k"),
    ("fluid Prandtl (TF_Pr)", "TF_Pr", "pr_fluid", "declares_pr", "value_pr"),
)


class _Recording(logging.Logger):
    """Keeps every warning/error the production loader emits.

    A config that merely *loads* is not necessarily a config whose parameters are
    still alive: the loader warns on unknown keys, on `has no effect` fallbacks and
    on deprecated spellings, and those warnings are the real inventory of stale
    parameters.  Silence would hide exactly what this census is for.
    """

    def __init__(self, name):
        super().__init__(name)
        self.records = []

    def handle(self, record):  # noqa: D102
        if record.levelno >= logging.WARNING:
            self.records.append(record.getMessage().strip().splitlines()[0])
        return None


def _rel(path: pathlib.Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return path.as_posix()


def _fmt_of(cfg) -> str:
    basic = cfg.get("basic") or {}
    if basic.get("axisym"):
        return "ax"
    return {2: "2D", 3: "3D"}.get(int(basic.get("dimension", 2)), "?")


def inspect_config(path: pathlib.Path) -> dict | None:
    """Load one config through the production path and report the risk rows."""
    import yaml

    sys.path.insert(0, str(ROOT / "src"))
    from LBM.run.runner import SimulationRunner
    from LBM.util.flag import THERMAL_DIFF_MODEL, THERMO_MODEL

    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        return None
    cfg.setdefault("basic", {})["arch"] = "cpu"

    quiet = _Recording("census")
    quiet.setLevel(logging.WARNING)
    runner = SimulationRunner(cfg, quiet)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()

    solid_present = bool(((cfg.get("initialCondition") or {}).get("solid")))
    thermal = bool((cfg.get("module") or {}).get("temperature"))

    def enum(name):
        return getattr(lb, name, None)

    MIX = THERMO_MODEL.MIXTURE
    DERIVED = THERMAL_DIFF_MODEL.DERIVED
    solid_arm = thermal and solid_present
    armed = {
        # what the kernel's ti.static dispatch actually takes for that quantity
        "cp_scalar": solid_arm and enum("TS_capacity_model") == THERMO_MODEL.CONSTANT,
        "cp_mixture": solid_arm and enum("TS_capacity_model") == MIX,
        "k_scalar": (solid_arm and enum("TS_diff_model") == DERIVED
                     and enum("TS_cond_model") == THERMO_MODEL.CONSTANT),
        "k_mixture": solid_arm and enum("TS_cond_model") == MIX,
        # the scalar is only the value in play when the conductivity model is
        # CONSTANT -- under POLYNOMIAL (the kappa(T) legs) the Horner table is,
        # and flagging that as "inherits 0.0258" is a false positive.
        "k_fluid": (thermal and enum("TF_diff_model") == DERIVED
                    and enum("TF_cond_model") == THERMO_MODEL.CONSTANT),
        "pr_fluid": thermal and enum("TF_diff_model") == THERMAL_DIFF_MODEL.PRANDTL,
    }

    def path_of(section, *keys):
        node = cfg.get(section) or {}
        for k in keys:
            node = node.get(k) if isinstance(node, dict) else None
            if node is None:
                return None
        return node

    def has(*spec):
        for section, keys in spec:
            if path_of(section, *keys) is not None:
                return True
        return False

    def one(*spec):
        """First declared scalar/dict found among the accepted key shapes, or None.
        Compared against what the solver field actually holds, so a key that the
        loader parses and then drops on the floor (the A4 / A39 pattern) shows up
        as a MISMATCH rather than as a passing 'declared: true'."""
        for section, keys in spec:
            node = path_of(section, *keys)
            if isinstance(node, dict):
                node = node.get("value")
            if node is not None:
                return node
        return None

    def table(*spec):
        for section, keys in spec:
            node = path_of(section, *keys)
            if isinstance(node, dict) and "value" not in node:
                return {k: float(v) for k, v in node.items() if _numeric(v)}
        return None

    SOLID, FLUID = "thermalPropertiesSolid", "thermalPropertiesFluid"
    decl = {
        "declares_solid_cp_scalar": has((SOLID, ("capacity", "value")),
                                   (SOLID, ("capacity", "cm"))),
        "declares_solid_cp_table": has((SOLID, ("solidCp",)), (SOLID, ("capacity", "table"))),
        "declares_solid_k_scalar": has((SOLID, ("conductivity", "value")),
                                  (SOLID, ("conductivity", "cond"))),
        "declares_solid_k_table": has((SOLID, ("solidCond",)), (SOLID, ("conductivity", "table"))),
        "declares_fluid_k": has((FLUID, ("conductivity", "value"))),
        "declares_pr": has((FLUID, ("Prandtl",))),
        "value_solid_cp": one((SOLID, ("capacity", "value")), (SOLID, ("capacity", "cm"))),
        "value_solid_cp_table": table((SOLID, ("solidCp",)), (SOLID, ("capacity", "table"))),
        "value_solid_k": one((SOLID, ("conductivity", "value")), (SOLID, ("conductivity", "cond"))),
        "value_solid_k_table": table((SOLID, ("solidCond",)), (SOLID, ("conductivity", "table"))),
        "value_fluid_k": one((FLUID, ("conductivity", "value"))),
        "value_pr": one((FLUID, ("Prandtl",))),
    }

    rows = []
    for label, attr, akey, dkey, vkey in CHECKS:
        if not armed[akey]:
            continue
        val = getattr(lb, attr, None)
        if hasattr(val, "to_numpy"):
            val = float(val.to_numpy().reshape(-1)[0])
        if isinstance(val, dict):
            shown = ", ".join(f"{k}={v:g}" for k, v in sorted(val.items()))
        elif val is None:
            shown = None
        else:
            shown = float(val)
        dv = decl[vkey]
        rows.append({"quantity": label, "solver_value": shown, "declared": bool(decl[dkey]),
                     "declared_value": (", ".join(f"{k}={v:g}" for k, v in sorted(dv.items()))
                                        if isinstance(dv, dict)
                                        else (float(dv) if _numeric(dv) else None))})
    return {"case": path.name, "rel": _rel(path), "format": _fmt_of(cfg), "rows": rows,
            "warnings": sorted(set(quiet.records))}


def _parse_pairs(text) -> dict:
    """'char=1500, wood=2400' -> dict, so per-phase tables can be compared."""
    out = {}
    for part in str(text).split(","):
        if "=" in part:
            k, _, v = part.partition("=")
            try:
                out[k.strip()] = round(float(v), 9)
            except ValueError:
                pass
    return out


def _numeric(v) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="configs/**/*.yaml")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--json", default=None)
    ap.add_argument("--one", default=None, help="(child) inspect a single config")
    args = ap.parse_args()

    if args.one:
        out = inspect_config(pathlib.Path(args.one))
        print(json.dumps(out or {}, ensure_ascii=False))
        return 0

    paths = sorted(pathlib.Path(p)
                   for p in glob.glob(str(ROOT / args.glob), recursive=True))
    results, errors = [], []
    for i in range(0, len(paths), args.batch):
        chunk = paths[i:i + args.batch]
        for p in chunk:
            try:
                r = subprocess.run([sys.executable, str(pathlib.Path(__file__)), "--one", str(p)],
                                   cwd=ROOT, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace", timeout=600)
            except Exception as e:
                errors.append((p.name, f"{type(e).__name__}"))
                continue
            line = next((o for o in reversed(r.stdout.splitlines()) if o.startswith("{")), None)
            if not line:
                tail = (r.stderr or "").strip().splitlines()[-1:] or ["no output"]
                errors.append((p.name, tail[0][:90]))
                continue
            rec = json.loads(line)
            rec["rel"] = _rel(p)
            results.append(rec)
        print(f"  {min(i + args.batch, len(paths))}/{len(paths)}", flush=True)

    at_risk = {}
    mismatch = {}
    for rec in results:
        for row in rec["rows"]:
            who = f'{rec["format"]}:{rec["case"]}'
            if not row["declared"]:
                at_risk.setdefault((row["quantity"], row["solver_value"]), []).append(who)
                continue
            dv, sv = row["declared_value"], row["solver_value"]
            if dv is None or sv is None:
                continue
            diff = (_parse_pairs(sv) != _parse_pairs(dv)) if "," in str(sv) or "," in str(dv) \
                else abs(float(sv) - float(dv)) > 1e-6 * max(abs(float(sv)), 1.0)
            if diff:
                bucket_key = (row["quantity"], f"declared {dv}")
                mismatch.setdefault(bucket_key, []).append(f"{who} -> {sv}")

    print(f"\nconfigs inspected: {len(results)}   load failures: {len(errors)}")
    for name, err in errors[:10]:
        print(f"    ! {name}: {err}")
    print("\n== inheriting a LIBRARY value while an armed branch reads it ==")
    if not at_risk:
        print("  none")
    for (quantity, value), cases in sorted(at_risk.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(cases):4d} x {quantity} = {value}")
        for c in cases[:6]:
            print(f"         {c}")
        if len(cases) > 6:
            print(f"         ... {len(cases) - 6} more")

    print("\n== declared a value but the kernel reads a DIFFERENT one (silent-drop class) ==")
    if not mismatch:
        print("  none")
    for (quantity, dv), cases in sorted(mismatch.items(), key=lambda kv: -len(kv[1])):
        print(f"  {len(cases):4d} x {quantity}: {dv}")
        for c in cases[:8]:
            print(f"         {c}")
        if len(cases) > 8:
            print(f"         ... {len(cases) - 8} more")
    if args.json:
        pathlib.Path(args.json).write_text(
            json.dumps({"results": results, "errors": errors}, indent=2, ensure_ascii=False),
            encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

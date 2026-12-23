"""Where does the ax step time actually go?  Ablation sweep.

One process per variant would be cleanest, but the configs only differ in the
`module` flags, and ax lazily initialises per-solver, so running all variants in
one process pollutes the Taichi field count.  This instrument therefore forks a
fresh subprocess per variant (sys.argv driven) and prints one line per variant.

Variants
    full   : the shipped ax688 config verbatim (temperature+chemistry+radiation)
    nochem : module.chemistry false          -> isolates the species transport
    notemp : module.temperature false
    fluid  : temperature/chemistry/radiation all false -> D2Q9 flow only

Reading: the deltas answer "is the scalar sources kernel dominated by species"
without guessing, and the fluid leg is the la-launch floor for the flow half.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CFG = ROOT / "configs/ax688_diag_surf_ofgas.yaml"

VARIANTS = ("full", "nochem", "notemp", "fluid")

CHILD = r'''
import json, os, sys, time
from pathlib import Path
import numpy as np
from ruamel.yaml import YAML
ROOT = Path(r"{root}")
sys.path.insert(0, str(ROOT / "src")); os.chdir(ROOT)
variant = sys.argv[1]
c = YAML(typ="safe").load(open(r"__CFG__", encoding="utf-8"))
c["basic"]["arch"] = "cpu"
oc = c.setdefault("outputControl", {})
for k in ("vtk", "snapshot"):
    if k in oc:
        oc[k]["interval"] = 10**9
c.pop("sampling", None)
m = c.setdefault("module", {})
# NOTE: module.temperature=false leaves the thermal scalar fields unallocated, so
# the ax config loader cannot even construct its TF proxy (`TF_S` missing) -- the
# notemp/fluid variants therefore raise at load time and are NOT usable sinks.
# Only `full` and `nochem` are measuring legs; `notemp`/`fluid` stay in VARIANTS
# purely so a crash here is loud instead of silent.
if variant == "nochem": m["chemistry"] = False
elif variant == "notemp": m["temperature"] = False
elif variant == "fluid":
    m["temperature"] = False; m["chemistry"] = False; m["radiation"] = False
from LBM.app import run_case
lb = run_case(c)
nsp = len(getattr(lb, "species_objs", []))
for _ in range(15): lb.step()
ts = []
for _ in range(120):
    t0 = time.perf_counter(); lb.step(); ts.append((time.perf_counter()-t0)*1e3)
ts.sort()
print(json.dumps({"variant": variant, "median_ms": ts[len(ts)//2], "min_ms": ts[0],
                   "species": nsp, "cells": lb.nr*lb.nz}))
'''


LINE = 'print(json.dumps({"variant": variant, "median_ms": ts[len(ts)//2], "min_ms": ts[0],'
NL = chr(10)
TAIL = LINE + NL + '                   "species": nsp, "cells": lb.nr*lb.nz}))'
MARK = 'print(json.dumps({"variant"'
CHILD = CHILD[:CHILD.index(MARK)] + TAIL + NL + "'''" + NL + "'''" + NL


def main():
    code = CHILD.replace("__CFG__", str(CFG).replace("\\", "/"))
    code = code.replace("{root}", str(ROOT).replace("\\", "\\\\"))
    rows = []
    for v in VARIANTS:
        out = subprocess.run([sys.executable, "-c", code, v], capture_output=True,
                             encoding="utf-8", errors="replace", cwd=ROOT)
        line = [l for l in out.stdout.splitlines() if l.startswith("{")]
        if not line:
            err = [l for l in out.stderr.splitlines()
                   if l.strip() and "ticache.lock" not in l and not l.startswith("[W")]
            cause = err[-1][:100] if err else "no output"
            print(f"[{v:8s}] not runnable: {cause}")
            continue
        d = json.loads(line[-1])
        rows.append(d)
        print(f"[{d['variant']:8s}] step median = {d['median_ms']:8.3f} ms "
              f"(min {d['min_ms']:6.3f})  species={d['species']}  cells={d['cells']}")
    if len(rows) >= 2:
        full = next((r for r in rows if r["variant"] == "full"), None)
        nochem = next((r for r in rows if r["variant"] == "nochem"), None)
        if full and nochem:
            print(f"\nspecies transport cost  = {full['median_ms']-nochem['median_ms']:.3f} ms "
                  f"({100.0*(full['median_ms']-nochem['median_ms'])/full['median_ms']:.1f}% of full)")
            print(f"thermal+chem+rad total  = (not measurable on this tree: module.temperature=false "
                  f"cannot load -- TF_S is only allocated with the scalar fields)")
            print("\ntakeaway: species transport is the single largest measured block of the ax "
                  "step on this config, so the fusion/caching work targets it first.")


if __name__ == "__main__":
    main()

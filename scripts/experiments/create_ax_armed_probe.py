# -*- coding: utf-8 -*-
"""Armed-lane variants: basic.dragSeedCompensation + basic.darcyExactIntegrator true.

Why: the bed config inherits `dragSeedCompensation: false` from its base, so the
log reports "drag seed compensation: False / exact-exponential Darcy integrator:
False" even though porousModel is darcy-high -- i.e. the darcy-high lane is NOT
armed.  These arms arm it explicitly (R50 text surgery, no YAML round-trip).
"""
import io, re

SRC = "benchmarks/park3_ax/dh_uniform_probe/ax_bed1mm_dt5m3.yaml"
ARMS = [
    ("armed_nochem_dc1e9", True, "60"),
    ("armed_chem_dc1e9", False, "250"),
]

src = io.open(SRC, encoding="utf-8").read()
for tag, nochem, end in ARMS:
    s = src.replace("  dragSeedCompensation: false",
                    "  dragSeedCompensation: true\n  darcyExactIntegrator: true")
    s = s.replace("  name: bed1mm_dt5m3", "  name: " + tag)
    s = s.replace("  endTime: 250", "  endTime: " + end)
    s = s.replace("bed1mm_dt5m3/", tag + "/")
    if nochem:
        s = re.sub(r"(rate-constant: \{A: )[^,]+", r"\g<1>0.0", s)
    io.open("benchmarks/park3_ax/dh_uniform_probe/ax_" + tag + ".yaml", "w",
            encoding="utf-8", newline="\n").write(s)
    print("wrote", tag, "nochem=", nochem)

# -*- coding: utf-8 -*-
"""Generate the no-gas (zero reaction rate) darcy-high probe legs.

Role: one-shot generator; reads ax_bed1mm_dt5m3.yaml and writes siblings whose
      three rate constants are 0.0 (no pyrolysis -> no gas source, no heat source),
      with a new darcy value / inlet velocity, name and output paths.
      Text surgery only (R50) -- no YAML round-trip.
Callers: manual, from scripts/experiments/ (not imported).
"""
import io, re

SRC = "benchmarks/park3_ax/dh_uniform_probe/ax_bed1mm_dt5m3.yaml"
# (tag, darcy, inlet_velocity) -- None keeps the base 0.01 m/s
ARMS = [
    ("nogas_dc1e9_dt5m3", "1.0125e+09", None),
    ("nogas_dc1e12_dt5m3", "1.0e+12", None),
    ("nogas_dc2e7_dt5m3", "2.0e+07", None),
    ("nogas_dc1e9_u0", "1.0125e+09", 0.0),
    ("nogas_dc1e9_u1m3", "1.0125e+09", 0.001),
]

def main():
    src = io.open(SRC, encoding="utf-8").read()
    for tag, dc, u0 in ARMS:
        s = re.sub(r"(rate-constant: \{A: )[^,]+", r"\g<1>0.0", src)
        s = s.replace("  name: bed1mm_dt5m3", "  name: " + tag)
        s = s.replace("  endTime: 250", "  endTime: 60")
        s = s.replace("bed1mm_dt5m3/", tag + "/")
        s = s.replace("      darcy: 1.0125e+09", "      darcy: " + dc)
        if u0 is not None:
            s = s.replace("      velocity:\n      - 0.0\n      - 0.01",
                          "      velocity:\n      - 0.0\n      - " + repr(u0))
        out = "benchmarks/park3_ax/dh_uniform_probe/ax_" + tag + ".yaml"
        io.open(out, "w", encoding="utf-8", newline="\n").write(s)
        print(tag, "rates0=", s.count("A: 0.0"), "u0=", u0)

if __name__ == "__main__":
    main()

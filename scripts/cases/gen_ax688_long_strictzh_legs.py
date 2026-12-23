"""Generate the #26 strict-format drho A/B legs from ax688_long_oftransport.yaml.

One knob per leg vs the strict control:
  ax688_long_strictzh          pyroMassSource: false
                               (control -- the key must stay explicit: since the
                               A19 merge the default is ON, see report §29.3)
  ax688_long_strictzh_drho     + pyroMassSource: true, cap 0.05       (#26)
  ax688_long_strictzh_drho_out  (was: + scalarOutflowIncomingOnly, retired
                              2026-11-15 -- now identical to _drho by design)
  ax688_long_strictzh_drho_cap50  cap 0.5 instead of 0.05             (#26: is the cap binding?)
  ax688_long_strictzh_drho_ent    + pyroMassSourceEnthalpy: true      (#32: birth-enthalpy companion)

The cap leg is the falsifier for "the source reaches the continuity at full
strength": the measured peak local demand in this production geometry is
3.48e-3 kg/m3/step (`` #24 audit), so
0.05 should sit 14x above the binding point -- and a leg that raises it 10x
must then be bit-identical to the 0.05 leg.
"""
import pathlib
import re

base = pathlib.Path("configs/ax688_long_oftransport.yaml").read_text(encoding="utf-8")

LEGS = {
    # `pyroMassSource: false` is part of the control's definition, not a no-op:
    # the switch flipped to default-ON with the A19 merge, so without the key
    # this leg would silently become a source-ON leg and stop being a control.
    "ax688_long_strictzh": ["  pyroMassSource: false"],
    "ax688_long_strictzh_drho": ["  pyroMassSource: true",
                                 "  pyroMassSourceCap: 0.05"],
    # #20 pairing: the species outlet closure used to be an extra key here.  It
    # is standard now (2026-11-15), so this leg is bit-identical to `_drho` --
    # kept because the archived report cites its name, and because "no delta"
    # is itself the finding: the pairing it was built to isolate is no longer a
    # choice.
    "ax688_long_strictzh_drho_out": ["  pyroMassSource: true",
                                     "  pyroMassSourceCap: 0.05"],
    "ax688_long_strictzh_drho_cap50": ["  pyroMassSource: true",
                                       "  pyroMassSourceCap: 0.5"],
    # #32: the same source WITH its birth-enthalpy companion.  The companion
    # defaults to ON whenever the source is on, so this leg's extra key is
    # documentation, not a switch -- what it pins is that the archived
    # `_drho` digits are the companion-OFF reading (report §27).
    "ax688_long_strictzh_drho_ent": ["  pyroMassSource: true",
                                     "  pyroMassSourceCap: 0.05",
                                     "  pyroMassSourceEnthalpy: true"],
}

for name, extra in LEGS.items():
    txt = base.replace("  name: ax688_long_oftransport", f"  name: {name}")
    txt = txt.replace("  streaming: ab\n", "  streaming: ab\n" + "\n".join(extra) + "\n")
    txt = txt.replace("path: vtk_ax688_long_oftransport", f"path: vtk_{name}")
    txt = txt.replace("output_dir: sampling_ax688_long_oftransport",
                      f"output_dir: sampling_{name}")
    assert f"name: {name}" in txt and "\n".join(extra) in txt
    assert f"vtk_{name}" in txt and f"sampling_{name}" in txt
    assert "oftransport" not in re.sub(r"#.*", "", txt).replace(
        "ax688_long_oftransport.yaml", ""), "leftover leg identifiers"
    pathlib.Path(f"configs/{name}.yaml").write_text(txt, encoding="utf-8", newline="\n")
    print("wrote", name, extra)

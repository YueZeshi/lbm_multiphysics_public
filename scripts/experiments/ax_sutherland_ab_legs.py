# -*- coding: utf-8 -*-
"""Emit the single-knob mu(T) A/B pair for the h300 flagship leg.

Role:
    pair generator for the "does the mu(T) wiring move the physics?" question.
    It derives two 200 s configs from
    ``park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml`` that are
    byte-identical except the viscosity model, and the two models are anchored to
    the SAME lattice viscosity at the cold reference temperature (305 K) -- so the
    only difference between the legs is the T-dependence of mu, not its level.
Callers:
    manual (``--emit`` writes the two files, ``--check`` re-verifies them against
    the base without writing). The judgement readout is
    ``scripts/experiments/ax_sutherland_ab_read.py`` (paired sampling CSVs).

Anchoring arithmetic (stated so the pair can be re-derived, not copied):

    nu_lu = mu * dt/dx^2,  mu(T) = As * T^(3/2)/(T + Ts)
    declared constant      : nu_phys = 1.5e-5  -> nu_lu(305 K) = 0.075000
    sutherland equivalent  : As = nu_phys * (T0+Ts)/T0^(3/2) = 1.3376e-6 (Ts=170)
    at furnace temperature : nu_lu(688 K) = 0.14066 = 1.876x the constant value

Why 200 s and not the full 1200 s window: the deficit this pair is asked about
(AGENTS/commit 62a46889: the gas decays inward, pellet 40-80 K under the furnace)
is already inside the burnout window at t=200 s -- te10 for this family is
364-403 s, wood is still ~90% there, and both legs are compared to each other,
not to the archives. A paired short window answers the sign and the size for 1/6
the machine time.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
BASE = os.path.join(ROOT, "configs",
                    "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml")
OUT_DIR = os.path.join(ROOT, "configs", "studies")
CONST = "ax_suth_ab_const.yaml"
SUTH = "ax_suth_ab_suth.yaml"

NU_PHYS = 1.5e-5          # the flagship's declared constant kinematic viscosity
T0 = 305.0                # Zuk Table 10 initial temperature = the anchor point
TS_SUTH = 170.0           # the solver's own default Sutherland Ts
END_S = 200.0


def as_anchoring_nu(nu_phys=NU_PHYS, T=T0, Ts=TS_SUTH):
    """Sutherland As that reproduces ``nu_phys`` at temperature ``T`` [Pa s / K^1.5]."""
    return nu_phys * (T + Ts) / T ** 1.5


def nu_lu(As, T, dt=5e-3, dx=1e-3, Ts=TS_SUTH):
    """The lattice viscosity the kernel will actually use at T."""
    return As * T ** 1.5 / (T + Ts) * dt / dx ** 2


HEAD_REPLACES = [
    # name / window / output isolation -- identical on both legs
    ("  name: park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt\n",
     "  name: __NAME__\n"),
    ("  endTime: 1200.0", f"  endTime: {END_S:.1f}"),
    ("    path: vtk_ax688_ofgeom_h300_ofalign_kt", "    path: vtk___TAG__"),
    ("    path: ckpt_ax688_ofgeom_h300_ofalign_kt", "    path: ckpt___TAG__"),
    ("  output_dir: sampling_ax688_ofgeom_h300_ofalign_kt",
     "  output_dir: sampling___TAG__"),
    # the surface probes must sit on the full-solid cell (commit ac385d61), the
    # _ofalign_kt copy still pointed them at the centre like the centre probes.
    ("    name: TS_surface\n    location: [0.0, 0.15]",
     "    name: TS_surface\n    location: [0.0, 0.162]"),
    ("    name: TF_surface\n    location: [0.0, 0.15]",
     "    name: TF_surface\n    location: [0.0, 0.162]"),
]

# gas-side probes on the same radial line as the pellet equator, so the pair reads
# the heat-delivery path (wall -> annulus -> gap -> surface -> centre) the way the
# probe ladder did.
EXTRA_PROBES = """  - type: point
    field: TF.S
    name: TF_wall
    location: [0.052, 0.15]
  - type: point
    field: TF.S
    name: TF_ann
    location: [0.02, 0.15]
  - type: point
    field: TF.S
    name: TF_gap
    location: [0.0137, 0.15]
"""

VISCOSITY_CONST = """  viscosity:
    type: constant
    value: 1.5e-5
"""

VISCOSITY_SUTH = """  viscosity:
    type: sutherland          # mu(T) live since (A41); anchored so
                              # nu_lu(305 K) == the constant leg's 0.075 exactly
    As: 1.3376e-06
    Ts: 170.0
"""


def build(name: str, tag: str, sutherland: bool):
    with open(BASE, "r", encoding="utf-8") as fh:
        text = fh.read()
    for old, new in HEAD_REPLACES:
        if text.count(old) != 1:
            raise SystemExit(f"anchor found {text.count(old)}x (need 1): {old!r}")
        text = text.replace(old, new)
    text = text.replace("__NAME__", name).replace("__TAG__", tag)
    if text.count(VISCOSITY_CONST) != 1:
        raise SystemExit("the base leg's constant viscosity block was not found "
                         "-- the pair would silently share one viscosity model")
    text = text.replace(VISCOSITY_CONST, VISCOSITY_SUTH if sutherland
                        else VISCOSITY_CONST)
    anchor = "\nradiationProperties:\n"
    if text.count(anchor) != 1:
        raise SystemExit("cannot locate radiationProperties to insert the probes")
    text = text.replace(anchor, "\n" + EXTRA_PROBES + anchor)
    return text


def check() -> int:
    """Re-derive the anchor arithmetic and the pair's single-knob property."""
    as_val = as_anchoring_nu()
    n305 = nu_lu(as_val, 305.0)
    n688 = nu_lu(as_val, 688.0)
    n879 = nu_lu(as_val, 879.0)
    nu_const_lu = NU_PHYS * 5e-3 / 1e-3 ** 2
    print("== mu(T) A/B pair: anchor arithmetic ==")
    print(f"  As anchoring nu_phys={NU_PHYS:.3g} m2/s at T0={T0:.0f} K : {as_val:.6e}")
    print(f"  nu_lu(305 K) = {n305:.6f}   (constant leg: {nu_const_lu:.6f})")
    print(f"  nu_lu(688 K) = {n688:.6f}  = x{n688 / n305:.3f} the constant value")
    print(f"  nu_lu(879 K) = {n879:.6f}  = x{n879 / n305:.3f}")
    if abs(n305 - nu_const_lu) > 1e-6:
        print("  FAIL: the sutherland leg does not start on the constant leg's nu")
        return 1
    # the emitted files must differ in exactly the viscosity block
    a = build("ax_suth_ab_const", "const", False)
    b = build("ax_suth_ab_suth", "suth", True)
    diff = [ln for ln in re.split(r"\n", a) if ln not in set(re.split(r"\n", b))]
    only_b = [ln for ln in re.split(r"\n", b) if ln not in set(re.split(r"\n", a))]
    print(f"== pair diff (lines only in const / only in suth): "
          f"{len(diff)} / {len(only_b)} ==")
    for ln in diff + only_b:
        if ln.strip():
            print(f"    | {ln}")
    if len(diff) > 8 or len(only_b) > 8:
        print("  FAIL: the pair drifted beyond name/window/output/viscosity")
        return 1
    return 0


def emit() -> int:
    rc = check()
    if rc:
        return rc
    os.makedirs(OUT_DIR, exist_ok=True)
    for fname, name, tag, suth in ((CONST, "ax_suth_ab_const", "const", False),
                                   (SUTH, "ax_suth_ab_suth", "suth", True)):
        path = os.path.join(OUT_DIR, fname)
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(build(name, tag, suth))
        print(f"wrote {os.path.relpath(path, ROOT)}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--emit", action="store_true")
    args = ap.parse_args(argv)
    return emit() if args.emit else check()


if __name__ == "__main__":
    sys.exit(main())

"""Generate the 879 K park3 ax legs whose physical properties are aligned to
OpenFOAM (`porousGasificationFoam`, benchmark case `macroTGA_879K-ax`).

Why this file exists
--------------------
Every number changed here was read out of the OF side, not fitted:

1. Solid conductivity 0.341 -> 0.2046 (wood) and 0.156 -> 0.0936 (char).
   `porousGasificationMedia/.../volPyrolysis.C` solves

       ddt(rho_s*(1-porosity)*cp, T) - laplacian(K*(1-porosity), T) = ...

   with `anisotropyK` = identity, so OF's effective solid diffusivity is
       alpha_OF = K*(1-eps) / (rho_s*(1-eps)*cp) = K / (rho_s*cp)
                = 0.341 / (1050*1800) = 1.804e-7 m2/s.
   Our kernel uses alpha = k_cfg / (cp * rhos_ref) with rhos_ref = 630 (frozen
   apparent density), so reproducing alpha_OF requires k_cfg = K*(1-eps).
   (Report section 7.10 removed the x0.6 factor by fitting a radial profile;
   the source shows the x0.6 factor was the correct pairing.)

2. Arrhenius form: **unchanged** (b = 0).  The solver registers two rate
   classes and the case picks the plain one:

       makeIRReactions(solidArrheniusReactionRate)             -> k = A*exp(-Ta/T)
       makeIRReactions(solidTemperatureArrheniusReactionRate)   -> k = A*T*exp(-Ta/T)

   and `typeName = "irreversible" + Rate::type + "HeterogeneousReaction"`,
   i.e. the keyword actually used in `constant/chemistryProperties`
   (`irreversibleSolidArrheniusHeterogeneousReaction`) is the **SolidArrhenius**
   (b = 0) variant.  Two independent checks agree:
     * char yield: OF ends at 18.36 % char, i.e. 28 % of the wood takes the
       `wood -> char1 -> 0.65 char` branch.  With b = 0 our leg ends at ~17 %,
       with b = 1 it ends at 33 % (the branch ratio k1/k2 = 796.8*exp(-3800/T)
       is b-independent, so the yield reads off the reaction temperature:
       662 K for OF vs 559 K for the b = 1 leg).
     * the b = 1 legs (kin / kin_k / full) convert X=10 % at 44-50 s but then
       run away and *stall* at X = 65-67 % (char 33 %), which is nowhere near
       OF's 81.6 % / experiment's 82.9 %.
   The only kinetic numbers that did need aligning are the activation
   temperatures: OF writes Ta = 1.78e4 / 1.4e4 / 1.9e4 K, i.e.
   Ea = 148001 / 116396 / 157966 J/mol (we had 148000 / 117000 / 161000).

3. Initial gas temperature TF: 305 -> 879 K.  OF's `0/T` is 879 K everywhere
   except the pellet interior (`system/setFieldsDict` re-stamps the sphere to
   305 K).  Our family started the whole gas field at 305 K, i.e. the pellet sat
   in a cold bath for the first ~15 s while OF's did not.

4. Radiation `exposedAreaFraction` 0.33 -> 1.0.  OF's P1 + border model
   deposits `borderAs * (G - 4 sigma Ts^4)` with G = 4 sigma Tamb^4, i.e.
   ~4*0.27 = 1.08 x A*sigma*(Tamb^4 - Ts^4) ~ 65-73 W at t=0 (measured two ways:
   dTs_avg/dt of mass_yields.csv over 0-5 s gives 68 W; the `radiationSh` field
   integrates to ~52-73 W over its 52 non-zero border cells).  With eps = 1.0,
   tau = 3 (G = 0.950) and f = 1.0 our book gives 0.95 * 67.6 = 64 W.

5. `pyroMassSourceEnthalpy` false -> true: OF's solid equation carries
   `- heatUpGas_` and the gas equation `+ heatUpGas`, i.e. the enthalpy of the
   mass leaving the solid is booked into the gas instead of being deleted.

Usage
-----
    python scripts/experiments/make_ax_T879_ofprops.py --end-time 150
    python scripts/experiments/make_ax_T879_ofprops.py --end-time 500 --only full
"""
from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks" / "park3_ax" / "bandcal_2026-10-26" / "ax_T879_bandcal.yaml"
OUT_DIR = ROOT / "benchmarks" / "park3_ax" / "ofprops_2026-10-27"

# (needle, replacement, expected count, tag)
EDITS: dict[str, list[tuple[str, str, int]]] = {
    # activation temperatures taken verbatim from OF's chemistryProperties
    # (Ta = Ea/R); the b exponent stays 0 -- see the module docstring.
    "ea": [
        (
            "rate-constant: {A: 2.0e10, b: 0.0, Ea: 148000.0}",
            "rate-constant: {A: 2.0e10, b: 0.0, Ea: 148001.0}",
            1,
        ),
        (
            "rate-constant: {A: 2.51e7, b: 0.0, Ea: 117000.0}",
            "rate-constant: {A: 2.51e7, b: 0.0, Ea: 116396.0}",
            1,
        ),
        (
            "rate-constant: {A: 1.38e10, b: 0.0, Ea: 161000.0}",
            "rate-constant: {A: 1.38e10, b: 0.0, Ea: 157966.0}",
            1,
        ),
    ],
    # solid conductivity: OF's composedK = K*(1-eps) vs rhoCp = rho_s*(1-eps)*cp
    "k": [
        (
            "thermal: {capacity: 1800, conductivity: 0.341}",
            "thermal: {capacity: 1800, conductivity: 0.2046}",
            1,
        ),
        (
            "thermal: {capacity: 1054, conductivity: 0.156}",
            "thermal: {capacity: 1054, conductivity: 0.0936}",
            2,
        ),
    ],
    # gas initial temperature: OF's 0/T is 879 K outside the pellet
    "tf": [
        ("    TF: 305", "    TF: 879", 1),
    ],
    # radiation: OF's P1 border deposition ~= A*sigma*(Tamb^4-Ts^4)
    "rad": [
        (
            "  exposedAreaFraction: 0.33                # GEOMETRY: A_rad = 0.33*4*pi*R^2 for the",
            "  exposedAreaFraction: 1.0                 # OF P1 border ~= A*sigma*dT^4 (generator doc)",
            1,
        ),
    ],
    # keep the enthalpy of the mass leaving the solid (OF heatUpGas)
    "enth": [
        ("  pyroMassSourceEnthalpy: false", "  pyroMassSourceEnthalpy: true", 1),
    ],
    # RADIATION DEPOSITION DEPTH.  OF's `radiationSh` is non-zero on only
    # **52** cells of its 332-cell staircase sphere -- i.e. ONE layer of
    # interface cells (0.5 mm radial x 1.5 mm axial), not the 1.5 mm shell
    # that `borderL` nominally names.  Our band at DX = 1 mm spreads the same
    # total power over 1.5 mm (69 cells), three times deeper, which flattens
    # the near-surface gradient (measured: our equator/mid/centre at 100 s is
    # 865/622/524 K vs OF's 917/553/479 K).  `band1` keeps the optical gain
    # bit-for-bit (tau = a_s*lambda = 3 -> G = 0.9502) while halving the
    # depth, so the ONLY thing that changes is where the power lands.
    "band1": [
        ("  bandThickness: 1.5e-3", "  bandThickness: 1.0e-3", 1),
        ("  bandAbsorption: 2000.0", "  bandAbsorption: 3000.0", 1),
    ],
    # exposedAreaFraction compensation for the DIGITAL (staircase) surface.
    # On volumeFraction:false the band's effective area is the digital surface
    # (0.00272 m^2), which app.py:2315 notes overestimates a convex body by
    # ~34% vs the analytic 4*pi*R^2 = 0.00203 m^2 (the area the PLIC path and
    # analyticSphere both renormalise to, and the area that matches OF's
    # ~54 W total).  Scale f by 0.00203/0.002585 = 0.785 so the band on the
    # staircase sphere delivers the SAME total power as analyticSphere while
    # still landing on the whole-cell (19.5%-mass) staircase border cells.
    "f0785": [
        ("  exposedAreaFraction: 0.33", "  exposedAreaFraction: 0.785", 1),
    ],
    # ofp_sc_b3: 2 mm band (deeper shell) with a_s=3000 -> tau = 6 -> G =
    # 1-exp(-6) = 0.9975 ~= OF's full-blackbody border (G_OF = 1.0).  f0748
    # restores the OF-matched ~54 W total (0.00203 m^2 effective area) on the
    # staircase digital surface (0.00272 m^2).  All parameter-only.
    "band2": [
        ("  bandThickness: 1.5e-3", "  bandThickness: 2.0e-3", 1),
        ("  bandAbsorption: 2000.0", "  bandAbsorption: 3000.0", 1),
    ],
    "f0748": [
        ("  exposedAreaFraction: 0.33", "  exposedAreaFraction: 0.748", 1),
    ],
    # DROP THE BAND ENTIRELY -> `surfaceAreaMode: analyticSphere`.
    # Measured energy book of the ofp leg : at t = 10 s the solid
    # holds E = sum(m*cp*(T-305)) = 837 J, while the radiation it was handed is
    # at most 64.2 W * 10 s = 642 J -- i.e. the band book over-delivers by
    # >= 1.30x, which is exactly the strictGeometry cut-cell figure the report
    # quotes (1.30x at step 1, 2.22x at step 300).  The documented-clean arm is
    # analyticSphere (0.91-1.00): exact 4*pi*R^2 on WHOLE border cells, the
    # same "one surface cell layer" counting that OF's 52 non-zero radiationSh
    # cells show.  Same total power to within the G = 0.95 factor (67.6 W vs
    # 64.2 W at t = 0), so this isolates the book.
    "analytic": [
        ("  deposition: band", "  # deposition: band  -> analyticSphere (energy-book audit)", 1),
        ("  bandThickness: 1.5e-3", "  # bandThickness: 1.5e-3  (analyticSphere: n/a)", 1),
        ("  bandAbsorption: 2000.0", "  # bandAbsorption: 2000.0  (analyticSphere: n/a)", 1),
        ("  bandEnergyBook: physical", "  # bandEnergyBook: physical  (analyticSphere: n/a)", 1),
        ("  type: mean_temp", "  type: mean_temp\n  surfaceAreaMode: analyticSphere", 1),
    ],
    "nox": [
        ("      exchangeCoef: 2.0", "      exchangeCoef: 0.0", 1),
    ],
    # STAIRCASE (digital) sphere instead of PLIC.  OpenFOAM's sphere is a
    # digital one -- `setFieldsDict sphereToCell` stamps porosity 0.4 into the
    # 332 cells whose CENTRE is inside R = 12.7 mm, and `whereIs_` is then 1 for
    # whole cells: its outermost radiating cell is a FULL cell with the full
    # 630 kg/m3 capacity.  Our PLIC sphere (`volumeFraction: true`) instead ends
    # in cut cells whose occupancy at the equator is 0.687, so the same surface
    # patch lands on 0.687 of a cell's thermal mass.  Against a grid-converged
    # 1-D reference of the same radiation law, our mass-weighted solid
    # temperature runs +11 K (t = 10 s) to +25 K (t = 20 s) while OpenFOAM's
    # runs +5 K to +7 K -- the cut-cell rim is the leading suspect.
    "stair": [
        ("    volumeFraction: true", "    volumeFraction: false", 1),
    ],
}

VARIANTS = {
    "base": (),                                  # reference: the shipped leg
    "kin": ("kin",),                             # WRONG on purpose (docstring #2)
    "kin_k": ("kin", "k"),
    "full": ("kin", "k", "tf", "rad", "enth"),   # ditto -- kept as a negative result
    "kfix": ("k",),                              # solid conductivity only
    "ofp": ("k", "tf", "rad", "enth", "ea"),     # the OF-aligned property set
    "ofp_f033": ("k", "tf", "enth", "ea"),       # same, radiation left at f = 0.33
    "ofp_k341": ("tf", "rad", "enth", "ea"),     # same, conductivity left at OF raw
    "ofp_b1": ("k", "tf", "rad", "enth", "ea", "band1"),  # + 1-cell radiation band
    "ofp_an": ("k", "tf", "rad", "enth", "ea", "analytic"),  # + exact energy book
    # Kill the gas<->solid exchange (h = 0).  Diagnostic for the energy audit:
    # the ofp / ofp_an legs hold E = 784-837 J of solid enthalpy at t = 10 s,
    # while the radiation they were handed caps at 64-68 W * 10 s = 642-676 J.
    # The only other channel into the solid is h*SAV*(T_f - T_s), and its rim
    # cells are CUT cells: our cell is 41 % solid at the equator, so the same
    # per-cell-volume coefficient lands on 41 % of the mass -- while OpenFOAM's
    # border cells are whole cells (whereIs = 1).  h = 0 isolates that channel.
    "ofp_nox": ("k", "tf", "rad", "enth", "ea", "analytic", "nox"),
    "ofp_sc": ("k", "tf", "rad", "enth", "ea", "analytic", "stair"),  # digital sphere
    # band deposition (volumetricSV) on the STAIRCASE sphere.  Unlike ofp_sc, this
    # keeps deposition:band (not analyticSphere): on volumeFraction:false the band
    # selects WHOLE border cells through the distance field, so the same total G*A
    # power lands on ~15.7% of the solid mass (OF's borderAs / 52-of-332 cells)
    # instead of the 4.3% thin interface shell.  band1 sets tau = 3000*1e-3 = 3
    # (G = 0.9502), identical to ofp's 2000*1.5e-3, so total power is unchanged.
    "ofp_sc_b1": ("k", "tf", "rad", "enth", "ea", "band1", "stair"),
    # ofp_sc_b1 over-delivered ~1.34x because the staircase DIGITAL surface area
    # (0.00272 m^2) replaces the analytic 4*pi*R^2 (0.00203 m^2) the code normally
    # renormalises to.  f0785 scales exposedAreaFraction by 0.00203/0.002585=0.785
    # so the band on the staircase sphere keeps the whole-cell (~19.5%-mass)
    # deposition BUT restores the OF-matched ~54 W total power.  Parameter-only.
    "ofp_sc_b2": ("k", "tf", "enth", "ea", "band1", "stair", "f0785"),
    # ofp_sc_b2 but with a 2 mm (deeper) band: deposits the SAME OF-matched
    # ~54 W over a 2-cell shell instead of 1, so the surface temperature peak
    # (which drives the fast early conversion) is lowered.  Tests whether the
    # residual ~30 s te gap is a surface-peak (parameter: depth) effect.
    "ofp_sc_b3": ("k", "tf", "enth", "ea", "band2", "stair", "f0748"),
    # Isolate the gas<->solid channel on the digital sphere.  ofp_sc's outer
    # shell jumps +168 K over t = 30..50 s while OpenFOAM's jumps +95 K; the
    # only remaining volumetric channel into the rim is h*SAV*(T_g - T_s), and
    # with SAV = 1e5 m^-1, h = 2 that term is gas-transport-limited, not
    # h-limited (one 1 mm rim cell holds ~3e-8 m^3 of gas, capacity ~3e-5 J/K).
    "ofp_sc_nox": ("k", "tf", "rad", "enth", "ea", "analytic", "stair", "nox"),
    # the full-length confirmation leg of the aligned set (end time is passed
    # on the command line; this tag exists so its output paths stay distinct)
    "ofp500": ("k", "tf", "rad", "enth", "ea"),
}


def build(tag: str, end_time: float) -> Path:
    text = BASE.read_text(encoding="utf-8")
    for key in VARIANTS[tag]:
        for needle, repl, count in EDITS[key]:
            found = text.count(needle)
            if found != count:
                raise SystemExit(
                    f"[{tag}] needle {needle!r} found {found}x, expected {count}x"
                )
            text = text.replace(needle, repl)

    # machine / bookkeeping: cpu arch, run length, per-tag output paths
    head = (
        f"# GENERATED by scripts/experiments/make_ax_T879_ofprops.py --variant {tag}\n"
        f"# Base: benchmarks/park3_ax/bandcal_2026-10-26/ax_T879_bandcal.yaml\n"
        f"# Property alignment vs OpenFOAM macroTGA_879K-ax: {', '.join(VARIANTS[tag]) or 'none (reference leg)'}\n"
        f"# See the module docstring of the generator for the source of every number.\n"
    )
    text = head + text
    text = _sub(text, "  arch: cuda", "  arch: cpu", 1)
    text = _sub(text, f"name: park_macro_ax_m3_T879_asphere_dry_ofgeom_h300_ax_T879_kfix",
                f"name: park3_ax_T879_{tag}", 1)
    text = _sub(text, "  endTime: 500", f"  endTime: {end_time:g}", 1)
    for token in ("baseline_band",):
        text = text.replace(f"ax_T879_{token}", f"ax_T879_{tag}")
        text = text.replace(f"ckpt_ax_T879_{token}", f"ckpt_ax_T879_{tag}")
        text = text.replace(f"snap_ax_T879_{token}", f"snap_ax_T879_{tag}")
    text = text.replace("runs/vtk_ax_T879_baseline_band", f"runs/vtk_ax_T879_{tag}")
    # checkpoint every 10 s so the solid energy book can be audited
    text = _sub(text, "    interval: 50.0", "    interval: 10.0", 1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"ax_T879_{tag}.yaml"
    out.write_text(text, encoding="utf-8")
    return out


def _sub(text: str, needle: str, repl: str, count: int) -> str:
    found = text.count(needle)
    if found != count:
        raise SystemExit(f"needle {needle!r} found {found}x, expected {count}x")
    return text.replace(needle, repl)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--end-time", type=float, default=150.0)
    ap.add_argument("--only", default=None, choices=sorted(VARIANTS))
    args = ap.parse_args()
    tags = [args.only] if args.only else ["ofp", "ofp_f033", "ofp_k341"]
    for tag in tags:
        print(build(tag, args.end_time).relative_to(ROOT))


if __name__ == "__main__":
    main()

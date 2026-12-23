"""Generate the LBM_ax thin-layer biomass pyrolysis sensitivity sweep.

Base case
---------
``configs/thin_layer_tube_ax_r15.yaml`` — the validated 90 s axisymmetric
tubular-furnace thin-layer pyrolysis case (jet | cavity | quartz wool |
biomass thin layer | quartz wool | cavity | outlet).  Every sweep leg is a
deep copy of that config with a small, explicit set of keys mutated, so the
whole family shares geometry, grid, kinetics, radiation model and sampling
layout and the differences are attributable.

Swept axes
----------
jet      inlet sweep velocity (leg table in *lattice* units; ``patch`` converts
         to SI because the base declares ``basic.units: si`` since)
dp       biomass particle diameter -> porosity / Darcy / specific surface
eps      biomass layer porosity -> Darcy / specific surface / fuel loading
ramp     linear furnace heating rate (TS face + radiation Tambient together)
Tplateau furnace setpoint at fixed wall temperature

Derivation chain (the "换算" requirement)
-----------------------------------------
The framework's Darcy key is a *resistance*, not a permeability.  From
``set_poro_Darcy`` (``coefDarcy *= dx**2``) and the Guo drag kernel
(``beta = eps * nu / rho * coefDarcy``, ``a -= beta * u``):

    beta_lu = eps * nu_lu * dc_yaml * dx**2 ,   nu_lu = nu_phys * dt / dx**2

Matching the physical Darcy body force per unit mass ``nu / K``:

    dc_yaml = 1 / (eps * K)          [K = permeability, m^2]

so a larger YAML ``darcy`` means a *less* permeable bed, consistent with the
existing family ordering (resistance: wool 2.5e3 < biomass 2.5e4 < particle
2.5e6 < wall 2.5e8, i.e. the wool zones are the most permeable and the wall
ring the least).

Carman-Kozeny for a granular bed, ``K = d_p^2 eps^3 / (180 (1-eps)^2)``,
gives the two scaling laws actually used below:

    dc(eps)      = 180 (1-eps)^2 / (eps^4 d_p^2)
    a_s(eps,d_p) = 6 (1-eps) / d_p                (specific surface)

``exchangeSurface`` in this framework is a volumetric S/V, i.e. exactly
``a_s``, so it is tied to the same expressions.  Both legs are *anchored* on
the validated baseline (eps=0.90, dc=2.5e4, exchangeSurface=5000) so the
reference leg reproduces the existing case bit-for-bit; only the *dependence*
is taken from Carman-Kozeny, not the absolute calibration (the baseline dc is
a calibrated value — at eps=0.90 no plausible sphere bed reproduces it, since
a 90 %-porous layer is fibrous/fluffy rather than granular).

Consequence, stated plainly: the ``dp`` leg holds the solid fraction fixed
(so fuel inventory is unchanged) and acts through *pore size* — permeability
and specific surface — while the ``eps`` leg additionally changes the
apparent density and hence the wood inventory.

Usage
-----
    .venv/Scripts/python.exe scripts/cases/gen_ax_bed_sweep.py
    .venv/Scripts/python.exe scripts/cases/gen_ax_bed_sweep.py --dry-run
"""

from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "configs" / "thin_layer_tube_ax_r15.yaml"
OUT_DIR = REPO / "configs" / "studies" / "ax_bed_sweep"

# ── Baseline (validated) biomass-layer parameters ──
EPS_REF = 0.90
DC_REF = 2.5e4           # YAML darcy resistance, 1/m^2
ES_REF = 5000.0          # volumetric S/V, 1/m
RHO_SKELETON = 1500.0    # kg/m^3 skeleton; baseline apparent rho 150 at eps=0.90
DP_REF = 2.0e-3          # m — reference "particle" size for the dp leg
H_LAYER = 5.0e-3         # m — zone_layer thickness (z in [13,18] mm)

# ── 180 (1-eps)^2 / eps^4 , normalised on the baseline ──
_KC_REF = 180.0 * (1.0 - EPS_REF) ** 2 / EPS_REF**4


def _kc_ratio(eps: float) -> float:
    """dc(eps)/dc_ref from Carman-Kozeny at fixed d_p."""
    return (180.0 * (1.0 - eps) ** 2 / eps**4) / _KC_REF


def _as_ratio(eps: float) -> float:
    """a_s(eps)/a_s_ref at fixed d_p."""
    return ((1.0 - eps) / eps) / ((1.0 - EPS_REF) / EPS_REF)


def dc_from_dp(dp: float) -> float:
    """Darcy resistance for particle diameter ``dp`` [m] at the baseline porosity."""
    return DC_REF * (DP_REF / dp) ** 2


def es_from_dp(dp: float) -> float:
    """Volumetric specific surface for particle diameter ``dp`` [m]."""
    return ES_REF * (DP_REF / dp)


def state_from_dp(dp: float) -> dict:
    return {
        "label": f"d_p={dp * 1e3:.0f} mm (N=H/d_p={H_LAYER / dp:.2f} layers)",
        "porosity": EPS_REF,
        "darcy": round(dc_from_dp(dp), 6),
        "exchangeSurface": round(es_from_dp(dp), 6),
        "rho": 150.0,
        "dp_mm": dp * 1e3,
    }


def state_from_eps(eps: float) -> dict:
    rho = (1.0 - eps) * RHO_SKELETON
    return {
        "label": f"eps={eps:.2f} (rho_apparent={rho:.0f} kg/m^3)",
        "porosity": eps,
        "darcy": round(DC_REF * _kc_ratio(eps), 6),
        "exchangeSurface": round(ES_REF * _as_ratio(eps), 6),
        "rho": rho,
        "dp_mm": DP_REF * 1e3,
    }


BASE_STATE = state_from_dp(DP_REF)


def _leg(
    name: str,
    tag: str,
    *,
    jet_lu: float = 0.04,
    bed: dict | None = None,
    ramp=None,
    plateau: float | None = None,
    wall_plateau: float = 873.0,
) -> dict:
    """Describe one sweep leg (values only; the YAML is patched in build())."""
    bed = bed or BASE_STATE
    return {
        "name": name,
        "tag": tag,
        "jet_lu": jet_lu,
        "bed": bed,
        "ramp": ramp,          # None | (rate_K_per_s, T_end_K)
        "plateau": plateau,    # None | fixed furnace temperature
        "wall_plateau": wall_plateau,
    }


def build_legs() -> list[dict]:
    """The 11-leg sweep: 1 control + 2 jet + 2 d_p + 2 eps + 3 ramp + 1 plateau."""
    legs = [
        # control: validated baseline reproduced with its own output dirs so the
        # existing sampling_ax_thin_r15/ is never overwritten.
        _leg("ref", "control: validated r15 baseline (fixed 873 K)"),

        # ── axis 1: inlet jet velocity (bc_v is in lattice units) ──
        _leg("jet_lo", "jet 0.02 LU = 0.05 m/s (0.5x)", jet_lu=0.02),
        _leg("jet_hi", "jet 0.08 LU = 0.20 m/s (2x)", jet_lu=0.08),

        # ── axis 2: particle diameter -> pore size (dc ∝ 1/d_p^2, a_s ∝ 1/d_p) ──
        _leg("dp1", "d_p 1 mm -> dc x4, S/V x2", bed=state_from_dp(1.0e-3)),
        _leg("dp4", "d_p 4 mm -> dc /4, S/V /2", bed=state_from_dp(4.0e-3)),

        # ── axis 3: bed porosity (changes Darcy, S/V and fuel inventory) ──
        _leg("eps85", "eps 0.85 -> denser bed, more fuel", bed=state_from_eps(0.85)),
        _leg("eps95", "eps 0.95 -> leaner bed, less fuel", bed=state_from_eps(0.95)),

        # ── axis 4: linear furnace heating rate, TS face + Tambient in sync ──
        _leg("ramp15", "linear ramp 15 K/s (900 K/min) -> 873 K",
             ramp=(15.0, 873.0)),
        _leg("ramp8", "linear ramp 8 K/s (480 K/min) -> 873 K",
             ramp=(8.0, 873.0)),
        _leg("ramp3", "linear ramp 3 K/s (180 K/min) -> 873 K",
             ramp=(3.0, 873.0)),

        # ── axis 5: furnace plateau temperature ──
        _leg("T1073", "fixed 1073 K furnace", plateau=1073.0, wall_plateau=1073.0),
    ]
    return legs


def patch(cfg, leg: dict) -> None:
    """Apply one leg's deltas to a deep copy of the base config."""
    name = f"ax_bed_{leg['name']}"
    bed = leg["bed"]

    cfg["basic"]["name"] = name
    cfg["basic"]["author"] = (
        f"ax thin-layer pyrolysis sensitivity sweep — {leg['tag']}; "
        f"base configs/thin_layer_tube_ax_r15.yaml"
    )
    cfg["basic"]["date"] = "2026-10-06"

    # ── the two drag closures, stated rather than inherited ──
    # This family was deleted on (collateral in the scalar-streaming
    # mode-zoo cleanup, commit 67883d6d: "删 studies/ax_bed_sweep") before it
    # ever produced a result, so it has no archived numbers to protect.  The
    # adjudication (「拖曳闭合标准流程化」) made the derived drag
    # velocity + wall mass projection the standard closure, so a NEW family is
    # generated on it and says so in the file -- the constructor defaults have
    # flipped twice in this repo's last week and a published leg must not ride
    # whichever side one happens to sit on.
    cfg["basic"]["dragSeedCompensation"] = True
    cfg["basic"]["wallMassProjection"] = True

    # ── the open z faces must be transparent to transported scalars ──
    # The base outlet is `flow: outlet_pressure` with `thermalFluid` and
    # `chemical` = zeroGradient -- exactly the face where, with this knob OFF,
    # the population that would stream IN from outside has no writer at all:
    # the outlet column is a permanent cold sink (h300 measured 348 K vs 688 K
    # at z=L, a frozen band relaxing ~sqrt(D t) upstream), and the species
    # export account on that face reports flux the face never delivered
    # (ledger #18; closed by this closure + the macro compensation).
    # This family's own mass-closure method (§7: escape = third column of the
    # outlet_flux CSV) is built on that readout, so it needs the closure armed.
    # 2026-11-15: nothing to arm -- the transparent closure is the standard path
    # at every directed-open z face whose scalar BC is zeroGradient, and the key
    # is retired (declaring it now raises).

    # ── inlet jet ──
    # The leg table is expressed in LATTICE velocity (that is how the axis was
    # designed: 0.04 LU = 0.1 m/s at dx=2.5e-4, dt=1e-4), but the config face is
    # SI since the `basic.units: si` migration.  Writing the LU
    # number straight into the YAML would silently rescale the whole jet axis by
    # dx/dt = 2.5e-3 (AGENTS: 生成器里凡程控写 velocity/bodyForce 的必须写 SI
    # 或显式设 units: lattice).  Convert here, from the base's own grid.
    dx = float(cfg["spaceControl"]["DX"])
    dt = float(cfg["timeControl"]["DT"])
    if str(cfg["basic"].get("units", "lattice")).lower() == "si":
        jet_write = leg["jet_lu"] * dx / dt
    else:
        jet_write = leg["jet_lu"]
    leg["jet_si"] = jet_write
    cfg["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, jet_write]

    # ── biomass layer constitutive state ──
    bio = cfg["initialCondition"]["solid"]["biomass"]
    bio["porosity"] = bed["porosity"]
    bio["darcy"] = bed["darcy"]
    bio["exchangeSurface"] = bed["exchangeSurface"]
    bio["rho"] = bed["rho"]
    cfg["initialCondition"]["chemical"]["wood"]["value"] = bed["rho"]

    # ── thermal program ──
    if leg["ramp"] is not None:
        rate, t_end = leg["ramp"]
        cfg["boundaryCondition"]["right"]["thermalSolid"] = {
            "type": "ramp",
            "start": 300.0,
            "rate": rate,
            "unit": "K/s",
            "end": t_end,
        }
        cfg["radiationProperties"] = {
            "type": "ramp",
            "start": 300.0,
            "rate": rate,
            "unit": "K/s",
            "end": t_end,
            "surfaceSV": 100,
        }
    elif leg["plateau"] is not None:
        cfg["boundaryCondition"]["right"]["thermalSolid"] = {
            "type": "fixedValue",
            "value": leg["wall_plateau"],
        }
        cfg["radiationProperties"]["type"] = "mean_temp"
        cfg["radiationProperties"]["Tambient"] = leg["plateau"]

    # ── output / sampling routing (one directory per leg) ──
    # clear is deliberately OFF: each leg owns a unique directory, and the
    # sampler opens its CSVs in "w" mode (truncate) unless --restart, so a
    # re-run needs no wholesale delete.  Leaving clear: true made every leg run
    # shutil.rmtree, which the host safe-delete hook blocks once its per-turn
    # budget (50 files) is exhausted — the leg then dies with rc=1 and looks
    # like a config failure.  See the smoke notes in the experiment report.
    cfg["outputControl"]["vtk"]["path"] = f"vtk_{name}"
    # `outputControl.vtk.interval` is in PHYSICAL SECONDS (the loader does
    # exportInterval = int(interval / lb.dt)), so the 3e5 this generator
    # originally wrote meant "every 3e5 SECONDS" -- i.e. no field ever lands
    # after step 0, which is exactly how the faithful legs lost the
    # ability to have their conclusions re-checked afterwards (report §25.7:
    # "全仓没有任何一条该家族腿留过终态场").  Derive the cadence from the run
    # length instead of writing a step count: 9 dumps over the window.
    n_frames = 9
    end_time = float(cfg["timeControl"]["endTime"])
    cfg["outputControl"]["vtk"]["interval"] = end_time / n_frames
    cfg["outputControl"]["vtk"]["clear"] = False
    cfg["outputControl"]["snapshot"]["path"] = f"snapshot_{name}.yaml"
    cfg["sampling"]["output_dir"] = f"sampling_{name}"
    cfg["sampling"]["clear"] = False

    # extra probes that only make sense once the bed is being swept
    items = cfg["sampling"]["items"]
    extra = [
        {"type": "point", "field": "TS.S", "name": "TS_wool_in_axis",
         "location": [0.0, 0.0115]},
        {"type": "point", "field": "TS.S", "name": "TS_cavity_up_axis",
         "location": [0.0, 0.005]},
        {"type": "point", "field": "TS.S", "name": "TS_wool_out_axis",
         "location": [0.0, 0.0195]},
        {"type": "point", "field": "TF.S", "name": "TF_wool_out_axis",
         "location": [0.0, 0.0195]},
        {"type": "point", "field": "TF.S", "name": "TF_cavity_up_axis",
         "location": [0.0, 0.005]},
        # ── what the dp / eps axes can actually move ──
        # The inlet is a *prescribed velocity* face, so the throughput is set by
        # continuity, not by the bed: a x4 change of `darcy` shows up as the
        # pressure drop the bed needs, and in this solver pressure = cs^2 * rho
        # (weakly compressible).  Without a density readout those two axes have
        # NO observable in the sampling plan at all -- every other item is
        # thermal or chemical.  Delta-rho across the layer is that readout;
        # N2 outlet flux is the control that says whether throughput really is
        # imposed (predicted: yes, hence ~flat across dp/eps).
        {"type": "point", "field": "rho", "name": "rho_below_layer_axis",
         "location": [0.0, 0.0135]},
        {"type": "point", "field": "rho", "name": "rho_above_layer_axis",
         "location": [0.0, 0.0175]},
        {"type": "global_integral", "field": "rho", "name": "rho_domain"},
        {"type": "outlet_flux", "field": "N2.S", "name": "N2_outlet"},
    ]
    existing = {it.get("name") for it in items if isinstance(it, dict)}
    for it in extra:
        if it["name"] not in existing:
            items.append(it)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run", action="store_true",
                    help="print the derived state table, write nothing")
    args = ap.parse_args()

    yaml = YAML()
    yaml.default_flow_style = False
    yaml.width = 4096

    with open(BASE, "r", encoding="utf-8") as f:
        base_cfg = yaml.load(f)

    legs = build_legs()

    print(f"base config : {BASE.relative_to(REPO)}")
    print(f"baseline bed: eps={EPS_REF:.2f} dc={DC_REF:.4g} S/V={ES_REF:.4g} "
          f"rho=150 d_p_ref={DP_REF * 1e3:.1f} mm")
    print(f"anchors     : KC ratio(eps=0.90) = {_kc_ratio(EPS_REF):.6f} (== 1), "
          f"a_s ratio = {_as_ratio(EPS_REF):.6f} (== 1)")

    # ── resistance scale, printed because it decides how to read the axes ──
    # The kernel's per-step drag factor is beta = eps * nu_lu * (dc * dx^2)
    # with nu_lu = nu_phys * dt / dx^2, i.e. dx cancels:
    #     beta_lu = eps * nu_phys * dc * dt          [dimensionless per step]
    # beta << 1 means the bed barely resists the flow within a step, so a x4
    # change of dc moves the velocity field by roughly x4 of a negligible term.
    # This is not a defect -- it says the family's `darcy` values are calibrated
    # numbers (the doc is explicit that absolute K is not claimed), and it is
    # the first thing to know before attributing any dp/eps sensitivity.
    dx0 = float(base_cfg["spaceControl"]["DX"])
    dt0 = float(base_cfg["timeControl"]["DT"])
    vis = base_cfg["flowProperties"]["viscosity"]
    nu0 = float(vis["value"] if isinstance(vis, dict) else vis)
    print(f"scale       : nu_phys={nu0:.4g} m^2/s  dx={dx0:g}  dt={dt0:g}")
    print()
    hdr = (f"{'leg':<8} {'jet[LU]':>8} {'jet[m/s]':>9} {'eps':>5} {'darcy':>10} "
           f"{'S/V':>8} {'rho':>6} {'beta/step':>10} {'K[m^2]':>9} {'ramp':>10}")
    print(hdr)
    print("-" * len(hdr))
    for leg in legs:
        bed = leg["bed"]
        ramp = (f"{leg['ramp'][0]:g} K/s" if leg["ramp"] else
                (f"fixed {leg['plateau']:.0f} K" if leg["plateau"] else "fixed 873 K"))
        jet_si = (leg["jet_lu"] * dx0 / dt0
                  if str(base_cfg["basic"].get("units", "lattice")).lower() == "si"
                  else leg["jet_lu"])
        beta = bed["porosity"] * nu0 * bed["darcy"] * dt0
        perm = 1.0 / (bed["porosity"] * bed["darcy"])
        print(f"{leg['name']:<8} {leg['jet_lu']:>8.2f} {jet_si:>9.3f} "
              f"{bed['porosity']:>5.2f} {bed['darcy']:>10.4g} "
              f"{bed['exchangeSurface']:>8.4g} {bed['rho']:>6.0f} "
              f"{beta:>10.3e} {perm:>9.2e} {ramp:>10}")

    if args.dry_run:
        print("\n[dry-run] no files written")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print()
    for leg in legs:
        cfg = copy.deepcopy(base_cfg)
        name = f"ax_bed_{leg['name']}"
        out_path = OUT_DIR / f"{leg['name']}.yaml"
        patch(cfg, leg)
        with open(out_path, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f)
        print(f"wrote {out_path.relative_to(REPO)}  ({name})")

    print(f"\n{len(legs)} configs -> {OUT_DIR.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

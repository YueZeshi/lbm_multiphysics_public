#!/usr/bin/env python
"""ax thermochemistry clamp A/B — fixture level, one mechanism per mode.

Run the SAME script in two isolated trees (`git archive`) and compare:

    git archive HEAD src | tar -x -C _tmp/ab_head
    # tree B = same archive + the clamp removed by hand
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TI_CPU_MULTI_THREAD=0 \
    PYTHONIOENCODING=utf-8 PYTHONPATH=_tmp/ab_head/src .venv/Scripts/python.exe \
        scripts/experiments/ax_thermochem_clamp_ab.py <mode>

Verifying `LBM.__file__` is printed at the top — an A/B whose tree is not pinned
is worthless (AGENTS: develop/feat confusion produced a retracted conclusion).

modes
-----
tsrect  `_step_sources.py:698`  scale_g = r * ti.max(S_local, 0.0) / sum_h
        The mode-20 TS pre-collision renormalisation.  Since the
        thermal fields are a LINEAR MAP with no floor (`_step_sources.py:1581-1593`:
        "negative S is a legal state"), and TF deliberately got the matching
        treatment — no fold, no rectification, because rectifying a cold
        anomaly measures as PHANTOM HEAT (measured 3.6x false heat for the
        floor clamp).  TS still has one `max(S, 0)` left, in this rescale.

        Fixture: whole domain porous, adiabatic (zeroGradient) on all four
        faces, no flow, no exchange, no radiation, no chemistry, uniform
        TS = 266 K inside a Trange of [300, 2000] => S = -0.02 (legal).
        Exact answer: NOTHING CHANGES — a uniform field is the closure's
        fixed point, and with no sources the inventory must be conserved.
        Prediction with the clamp: scale_g = r*0/sum_H = 0 zeroes the whole
        distribution, macro recovery reads S = 0 => T jumps to the band floor
        (300 K) in ONE step = +34 K of phantom heating and a destroyed
        thermal inventory.
        Activity control: the same fixture at T = 400 K (S = +0.0588) must be
        a fixed point in BOTH trees — otherwise the leg proves nothing.

arrl    `_chemical.py:44-45,376`  Arrhenius LUT domain [300, 2500] K.
        The table stores the EXPONENT -Ea/(R*T), which is exactly linear in
        1/T, and interpolates with 1/T weights => inside the domain it is
        identically the direct rate (census measures max rel. deviation
        2.86e-14).  Its only real effect is the truncation: below 300 K the
        exponent PLATEAUS at its 300 K value while the b=0 prefactor carries
        no penalty, so a cold cell reacts at the 300 K rate.
        Reported here as rate ratios (pure math, exact replication of the
        kernel's interpolation) for the reactions the Park scheme declares.
"""
from __future__ import annotations

import json
import math
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

NR, NZ = 12, 4
T_LO, T_HI = 300.0, 2000.0        # Trange -> v_ref = 300, v_scale = 1700
D_LU = 0.2                         # in the CFL window => substep m = 1
STEPS = 20


def _ts_fixture(T_phys: float, steps: int = STEPS):
    """Uniform whole-domain solid at T_phys, adiabatic everywhere, no sources."""
    import numpy as np  # noqa: F401  (kept local so the arrl mode needs no numpy)
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, debug=False, default_fp=ti.f32)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isPoro=True,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_fluid_Trange([T_LO, T_HI])
    s.set_solid_Trange([T_LO, T_HI])
    for face in range(4):
        s.set_TF_BC(face, BC.zeroGradient)
        s.set_TS_BC(face, BC.zeroGradient)
    s.solid.fill(0.5)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    s.set_solid_thermal_diff(D_LU)
    s.set_solid_capacity(1500.0)
    s.set_solid_conductivity(0.2)
    # set_initial_temperature writes the LINEAR-MAP normalised value with no
    # floor, and re-seeds g_comp from S (`_io.py:1608-1625`) — so a negative S
    # is representable consistently in S and in the distribution.
    s.set_initial_temperature(T_phys)
    s.init_simulation()

    def readout():
        S = s.TS_S.to_numpy()
        Stf = s.TF_S.to_numpy()
        r = s.r_field.to_numpy()[:, None]
        rb = np.broadcast_to(r, S.shape)
        H = sum(s.TS_g_comp[q].to_numpy() for q in range(5))
        # RING-WEIGHTED mean temperature: an unweighted S.mean() over-weights
        # the outer annuli and is NOT a conserved quantity (same trap as
        # uz.mean() vs U_flux in the ax flow V&V conventions).  Only
        # sum(r*S)/sum(r) can distinguish "phantom heating" from
        # "redistribution at constant inventory".
        s_ring = float((r * S).sum() / rb.sum())
        return {
            "T_mean": float(s.TS_v_ref + s.TS_v_scale * S.mean()),
            "T_ring_mean": float(s.TS_v_ref + s.TS_v_scale * s_ring),
            "TF_ring_mean": float(s.TF_v_ref + s.TF_v_scale
                                  * float((r * Stf).sum() / rb.sum())),
            "S_mean": float(S.mean()),
            "S_ring_mean": s_ring,
            "T_min": float(s.TS_v_ref + s.TS_v_scale * S.min()),
            "T_max": float(s.TS_v_ref + s.TS_v_scale * S.max()),
            # ring-weighted inventory of the recovered field and of the
            # distribution: with no sources both must be constant.
            "inv_S": float((r * S).sum()),
            "inv_H": float(H.sum()),
        }

    before = readout()
    traj = [before]
    for _ in range(steps):
        s.step()
        traj.append(readout())
    return before, traj, traj[-1]


def mode_tsrect() -> dict:
    out = {"mode": "tsrect", "fixture": f"{NR}x{NZ} dx=dt=1 d_lu={D_LU} "
           f"Trange=[{T_LO},{T_HI}] adiabatic all faces, no flow/exchange/"
           "radiation/chemistry", "steps": STEPS, "legs": {}}
    for label, T in (("cold_below_band", 266.0), ("control_in_band", 400.0)):
        before, traj, after = _ts_fixture(T)
        dT_mean = after["T_mean"] - before["T_mean"]
        rel_inv = ((after["inv_H"] - before["inv_H"]) / abs(before["inv_H"])
                   if before["inv_H"] else float("nan"))
        rel_inv_S = ((after["inv_S"] - before["inv_S"]) / abs(before["inv_S"])
                     if before["inv_S"] else float("nan"))
        out["legs"][label] = {
            "T_input_K": T,
            "S_initial": before["S_mean"],
            "T_mean_before": before["T_mean"],
            "T_mean_after": after["T_mean"],
            "T_mean_shift_K": dT_mean,
            "inv_H_relative_change": rel_inv,
            "inv_S_relative_change": rel_inv_S,
            "T_mean_per_step": [round(p["T_mean"], 4) for p in traj],
            "inv_S_per_step": [p["inv_S"] for p in traj],
        }
        print(f"[tsrect/{label}] T {before['T_mean']:.4f} -> {after['T_mean']:.4f} K"
              f"  (shift {dT_mean:+.4f} K)   inv_H rel {rel_inv:+.3e}"
              f"   inv_S rel {rel_inv_S:+.3e}")
        print(f"    first steps: {[round(p['T_mean'], 2) for p in traj[:6]]}"
              f"   last: {[round(p['T_mean'], 2) for p in traj[-3:]]}")
    cold = out["legs"]["cold_below_band"]
    ctrl = out["legs"]["control_in_band"]
    out["cold_leg_moved"] = abs(cold["T_mean_shift_K"]) > 1e-3
    out["control_leg_is_fixed_point"] = abs(ctrl["T_mean_shift_K"]) < 1e-3
    out["reading"] = ("the sub-band uniform state DRIFTS (see shift) — this "
                      "script does not attribute it; compare the same JSON "
                      "across trees"
                      if out["cold_leg_moved"] else
                      "sub-band uniform state is a fixed point")
    print(f"cold leg moved: {out['cold_leg_moved']}   "
          f"control is fixed point: {out['control_leg_is_fixed_point']}")
    print(out["reading"])
    return out


def mode_arrl() -> dict:
    """Rate ratios of the LUT clamp vs the direct Arrhenius law (pure math)."""
    sys.path.insert(0, os.path.join("src"))
    from LBM.util.constant import R as _R  # only for the constant; no solver

    Ea_by_name = {  # from configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml
        "M1_wood_to_tar": 148000.0,
        "M2_wood_to_intermediate": 117000.0,
        "M3_inter_to_char_gas": 161000.0,
        "D0_drying": 24100.0,
    }
    A_by_name = {"M1_wood_to_tar": 2.0e10, "M2_wood_to_intermediate": 2.51e7,
                 "M3_inter_to_char_gas": 1.38e10, "D0_drying": 13.6}
    t_min, t_max, bins = 300.0, 2500.0, 50

    def lut_rate(T, Ea, A):
        dtb = (t_max - t_min) / bins
        t_c = min(max(T, t_min), t_max)
        bf = min((t_c - t_min) / dtb, bins - 1)
        lo = int(bf)
        inv_lo = 1.0 / (t_min + lo * dtb)
        inv_hi = 1.0 / (t_min + (lo + 1) * dtb)
        w = (1.0 / t_c - inv_lo) / (inv_hi - inv_lo)
        ln_val = (1 - w) * (-Ea / (t_min + lo * dtb) / _R) + w * (-Ea / (t_min + (lo + 1) * dtb) / _R)
        return A * math.exp(ln_val)          # b = 0 for every declared reaction

    def direct(T, Ea, A):
        return A * math.exp(-Ea / (_R * T))

    rows = {}
    for name, Ea in Ea_by_name.items():
        A = A_by_name[name]
        per_T = {}
        for T in (250.0, 266.0, 290.0, 305.0, 400.0, 500.0, 688.0, 2300.0, 3000.0):
            d = direct(T, Ea, A)
            per_T[f"{T:g}"] = {
                "direct_1_per_s": d,
                "lut_1_per_s": lut_rate(T, Ea, A),
                "lut_over_direct": (lut_rate(T, Ea, A) / d) if d > 0 else None,
            }
        rows[name] = per_T
        worst_cold = max((v["lut_over_direct"] for k, v in per_T.items()
                          if float(k) < t_min and v["lut_over_direct"]), default=1.0)
        # absolute significance: a plateau rate only matters if it is large
        # enough to convert something within a run
        k_at_floor = lut_rate(t_min, Ea, A)
        print(f"[arrl/{name}] cold-side plateau factor up to x{worst_cold:.4g}; "
              f"rate at the 300 K floor = {k_at_floor:.3e} 1/s "
              f"(tau = {1.0 / k_at_floor:.3e} s)"
              + ("  <-- CAN MATTER in a 1200 s run" if k_at_floor * 1200 > 1e-3
                 else "  negligible (rate itself frozen)"))
    out = {"mode": "arrl", "lut_domain_K": [t_min, t_max], "rows": rows}
    return out


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "tsrect"
    import LBM
    print(f"tree: {LBM.__file__}")
    print(f"python: {sys.executable}")
    res = mode_tsrect() if mode == "tsrect" else mode_arrl()
    path = os.path.join("_tmp", f"clamp_ab_{mode}.json")
    os.makedirs("_tmp", exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

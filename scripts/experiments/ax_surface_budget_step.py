#!/usr/bin/env python
"""One-step energy audit of the ax macro-TGA solid: what actually heats it?

WHY A STEP, NOT A LADDER
========================
The checkpoint-ladder budget (`ax_shell_envelope_vs_reference.py`) does not
close: the sources integrate to ~15 W while the stored-energy rate reads
22-30 W over t = 50-100 s.  Every term in that reconstruction is an
assumption -- cell volume, cp, rhos, the exchange factor, the S/V convention --
so arguing about which one is wrong from the outside is hopeless.  This probe
removes the assumptions: restore a checkpoint, take ONE step, and read the
fields the solver itself wrote.

It answers, per step, with no reconstruction at all:

    E_solid(after) - E_solid(before)          what the solid gained
    E_gas(inside the particle)(after) - before what the particle's pore gas lost
    P_rad * dt                              the radiative deposit (closed form)

and then the identity that must hold if the two solid source sites are the only
ones:

    dE_solid  ==  P_rad*dt  -  dE_gas

Anything left over is a term this audit did not know about, and the probe names
it by printing the per-cell TS_dS breakdown instead of hiding it in a sum.

  WHY RUN THE CASE INSTEAD OF RESTORING A CHECKPOINT
=================================================
The first version restored a checkpoint.  That trips the porous drag-lane guard
(`_ckpt_load_poro`: "cannot be silently switched -- restart with the original
porousMedia.model / drag-lane configuration"), because the lane is compiled
into the solver and the restored lane must be re-declared through exactly the
same config path the leg used.  Rather than duplicate that plumbing and its
failure modes, the probe now runs the case itself for `--seconds` and audits the
last step.  Same measurement, one code path, no checkpoint compatibility rules.

  PYTHONPATH=src .venv/Scripts/python.exe \\
      scripts/experiments/ax_surface_budget_step.py --seconds 50 \\
          --set initialCondition.solid.particle.porousModel=darcy-high \\
          --set initialCondition.solid.particle.darcy=6.0e10
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--config",
        default=str(ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign.yaml"),
    )
    ap.add_argument(
        "--seconds",
        type=float,
        default=50.0,
        help="run the case this long, then audit the step after it",
    )
    ap.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        help="dotted.key=value, applied exactly as the leg driver does",
    )
    ap.add_argument(
        "--drop",
        dest="drops",
        action="append",
        default=[],
        help="dotted.key to DELETE.  Needed for a truly closed solid: "
        "the emissivity UDF OWNS the per-cell value while armed "
        "(LBM_ax._io.set_emissivity_udf: 'the formula owns the "
        "base value too'), so zeroing `emissivity:` does NOT "
        "switch radiation off -- only removing the UDF does.  "
        "The first two 'closed' runs were not closed and their "
        "drift numbers mean nothing.",
    )
    ap.add_argument(
        "--closed",
        action="store_true",
        help="kill every solid source and check that the D2Q5 solid "
        "transport conserves the stored energy",
    )
    ap.add_argument(
        "--audit-steps", type=int, default=1, help="steps to accumulate the budget over"
    )
    ap.add_argument("--json", default=None, help="write the summary here")
    args = ap.parse_args()

    import logging

    from LBM.run.runner import SimulationRunner

    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    for ov in args.overrides:
        key, _, raw = ov.partition("=")
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node[parts[-1]] = yaml.safe_load(raw.strip())
        print(f"override: {key} = {raw}")
    for key in args.drops:
        node = cfg
        parts = key.strip().split(".")
        for p in parts[:-1]:
            node = node.setdefault(p, {})
        node.pop(parts[-1], None)
        print(f"dropped: {key}")
    dt = float(cfg["timeControl"]["DT"])
    cfg["timeControl"] = {"startTime": 0, "endTime": args.seconds, "DT": dt}
    outc = cfg.setdefault("outputControl", {})
    outc["vtk"] = {"interval": 1e9}
    outc["snapshot"] = {"interval": 1e9}
    outc["checkpoint"] = {"enabled": False}
    cfg.pop("sampling", None)

    runner = SimulationRunner(cfg, logging.getLogger("ax-surface-budget"))
    runner.run(mode="production")
    lb = runner.lb
    print(f"auditing at t = {lb.tLattice * lb.dt:.3f} s")

    dx, dt = float(lb.dx), float(lb.dt)
    nr, nz = lb.nr, lb.nz
    r = (np.arange(nr) + 0.5) * dx
    V = 2.0 * np.pi * r[:, None] * dx * dx * np.ones((1, nz))
    rhos = lb.rhos.to_numpy()
    solid = rhos > 0
    Tamb = float(lb.TS_Tambient.to_numpy().ravel()[0])
    sv = lb.TS_radiation_surface.to_numpy() / dx

    def snapshot():
        ts = lb.TS_S.to_numpy() * lb.TS_v_scale + lb.TS_v_ref
        tf = lb.TF_S.to_numpy() * lb.TF_v_scale + lb.TF_v_ref
        return ts, tf

    ts0, tf0 = snapshot()
    cp_s = 2400.0
    cp_f = 1000.0
    ramp = np.clip((ts0 - 450.0) / 100.0, 0.0, 1.0)
    eps_udf = 0.7 + 0.22 * ramp
    eps_field = lb.TS_emissivity.to_numpy()
    print(
        f"  SOURCES AS LOADED: exchangeCoef max = "
        f"{float(lb.TS_exchangeCoef.to_numpy().max()):.4g}   "
        f"exchangeSurface max = "
        f"{float(lb.TS_exchangeSurface.to_numpy().max()):.4g}   "
        f"emissivity field max = {float(eps_field.max()):.4g}   "
        f"S/V max = {float(sv.max()):.6g} 1/m"
    )
    if getattr(lb, "emis_udf_on", False):
        probe_T = np.array([305.0, 500.0, 688.0])
        print(
            f"  emissivity UDF armed: eps(305/500/688 K) = "
            f"{np.asarray(lb.TS_emis_udf_np(probe_T)).tolist()}"
        )
    else:
        print("  emissivity UDF NOT armed -> the kernel falls back to the emissivity field")
    E_s0 = float(np.sum(solid * cp_s * rhos * ts0 * V))
    E_f0 = float(np.sum(solid * cp_f * lb.rho.to_numpy() * tf0 * V))
    E_uniform_305 = float(np.sum(solid * cp_s * rhos * 305.0 * V))

    if args.closed:
        # No sources at all: the stored energy must stay at the uniform 305 K
        # value to f32 round-off.  This is the one transport statement the
        # source budget cannot make, because it needs no source reconstruction.
        drift = E_s0 - E_uniform_305
        print(f"  CLOSED SYSTEM: uniform-305 reference E = {E_uniform_305:.6f} J")
        print(f"  E_solid after {args.seconds:g} s             = {E_s0:.6f} J")
        print(
            f"  drift                            = {drift:+.6e} J "
            f"({100.0 * drift / E_uniform_305:+.4f} %)"
        )
        ptp = float(ts0[solid].max() - ts0[solid].min())
        print(f"  TS still uniform (ptp = {ptp:.3e} K) -> the field stayed alive")
        print(
            "  => a non-zero drift is TS TRANSPORT non-conservation; inside "
            "1e-3 % is the f32 floor."
        )
        return 0

    eps_u = eps_udf
    p_rad_closed = float(np.sum(eps_u * 5.67e-8 * (Tamb**4 - ts0**4) * sv * V))
    area = 4.0 * np.pi * 0.0127**2
    print(f"  window run to t = {args.seconds:g} s")
    print(f"  t = {lb.tLattice * lb.dt:.3f} s   dt = {dt:g} s   dx = {dx:g} m")
    print(f"  solid cells {int(solid.sum())}   Tambient = {Tamb:.1f} K")
    print(f"  E_solid(0)   = {E_s0:12.4f} J")
    print(f"  E_gas_in(0)  = {E_f0:12.4f} J")
    print(
        f"  P_rad closed form = {p_rad_closed:9.4f} W  ({p_rad_closed / area:.1f} W/m2 of 4 pi R^2)"
    )
    print(f"  sum(S/V)*V = {float(np.sum(sv * V)):.6e} m2   4 pi R^2 = {area:.6e} m2")

    n_steps = int(getattr(args, "audit_steps", 1))
    # Accumulate over N steps: the per-step difference is noisy (BGK), but a
    # SYSTEMATIC bias in how much of TS_dS reaches the field does not average
    # away, while the one-step phase offset (TS_dS is cleared and re-accumulated
    # at the top of step_ab_macro_scalar, i.e. it holds the NEXT step's sources)
    # cancels in the total.
    e_hist = [E_s0]
    src_tot = 0.0
    dS_pending = lb.TS_dS.to_numpy().copy()
    ts_before = snapshot()[0].copy()
    for _ in range(n_steps):
        src_tot += float(
            np.sum(np.where(solid, lb.TS_dS.to_numpy() * cp_s * rhos * lb.TS_v_scale * V, 0.0))
        )
        if _ == 0:
            dS_pending = lb.TS_dS.to_numpy().copy()
        lb.step()
        e_hist.append(float(np.sum(solid * cp_s * rhos * snapshot()[0] * V)))
    dE_s = e_hist[-1] - e_hist[0]
    dE_per_step = np.diff(np.asarray(e_hist))

    # ── per-cell dS -> dT application ratio ────────────────────────────────
    # TS_dS is cleared and re-accumulated at the top of step_ab_macro_scalar,
    # so the array read BEFORE step n is what step n applied to the field.  A
    # uniform-1 ratio means the source reaches the macroscopic temperature
    # exactly; a constant ratio != 1 is a scaling defect in the application
    # path; a ratio that varies by cell localises a closure defect.
    dT_applied = snapshot()[0] - ts_before
    dS_phys = dS_pending * lb.TS_v_scale
    ratio_cell = np.full_like(dT_applied, np.nan)
    sel = solid & (np.abs(dS_phys) > 1e-6 * max(float(np.abs(dS_phys).max()), 1e-30))
    if sel.any():
        ratio_cell[sel] = dT_applied[sel] / dS_phys[sel]
    finite = ratio_cell[np.isfinite(ratio_cell)]
    dS_tot = float(np.sum(np.where(solid, dS_phys * cp_s * rhos * V, 0.0)))
    dT_tot = float(np.sum(np.where(solid, dT_applied * cp_s * rhos * V, 0.0)))
    print()
    print("  per-cell application ratio dT_applied / dS_pending (one step):")
    if finite.size:
        print(
            f"    n={finite.size}  min={finite.min():.6f}  "
            f"median={np.median(finite):.6f}  max={finite.max():.6f}"
        )
    else:
        print("    no cell had a non-zero pending dS -- nothing to compare")
    print(
        f"    totals over that step: dS={dS_tot:+.6e} J  dT={dT_tot:+.6e} J  "
        f"ratio={dT_tot / dS_tot if abs(dS_tot) > 1e-30 else float('nan'):.6f}"
    )
    print(
        f"  {n_steps} audited steps: dE_solid total = {dE_s:.6e} J "
        f"({dE_s / (n_steps * dt):.3f} W average)"
    )
    print(
        f"    per-step dE_solid: mean {dE_per_step.mean():+.6e} J   "
        f"min {dE_per_step.min():+.6e}   max {dE_per_step.max():+.6e}   "
        f"ptp {np.ptp(dE_per_step):.3e}"
    )
    print(
        f"  TS_dS energy accumulated over the same steps = {src_tot:.6e} J "
        f"({src_tot / (n_steps * dt):.3f} W)"
    )
    ratio = dE_s / src_tot if abs(src_tot) > 1e-30 else float("nan")
    print(
        f"  RATIO dE_solid / sources = {ratio:.4f}"
        + ("   <-- a ratio != 1 is the missing term" if abs(ratio - 1.0) > 0.02 else "")
    )
    ts1, tf1 = snapshot()
    E_f1 = float(np.sum(solid * cp_f * lb.rho.to_numpy() * tf1 * V))
    dE_f = E_f1 - E_f0
    rad_step = p_rad_closed * dt * n_steps
    resid = dE_s - (rad_step - dE_f)
    summary = {
        "window_s": args.seconds,
        "audit_steps": n_steps,
        "overrides": args.overrides,
        "drops": args.drops,
        "dt": dt,
        "dx": dx,
        "n_solid": int(solid.sum()),
        "tambient_K": Tamb,
        "P_rad_closed_W": p_rad_closed,
        "area_identity_rel": abs(float(np.sum(sv * V)) - area) / area,
        "dE_solid_J": dE_s,
        "dE_solid_W": dE_s / (n_steps * dt),
        "src_TSdS_J": src_tot,
        "src_TSdS_W": src_tot / (n_steps * dt),
        "ratio_dE_over_sources": ratio,
        "per_step_dE_mean_J": float(dE_per_step.mean()),
        "per_step_dE_ptp_J": float(np.ptp(dE_per_step)),
    }
    if args.json:
        pathlib.Path(args.json).write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    print()
    print(f"  after {n_steps} audited step(s):")
    print(f"    dE_solid            = {dE_s:12.6f} J")
    print(f"    dE_gas (particle)   = {dE_f:12.6f} J")
    print(f"    P_rad * N*dt        = {rad_step:12.6f} J")
    print(
        f"    identity residual   = {resid:12.6f} J "
        f"({100.0 * resid / rad_step if rad_step else float('nan'):+.2f} % of the "
        "radiative deposit)"
    )
    print()
    print("  per-cell TS_dS, the sites themselves (top 6 by |energy|):")
    ds = lb.TS_dS.to_numpy()
    e = np.where(solid, ds * cp_s * rhos * lb.TS_v_scale * V, 0.0)
    flat = np.abs(e).ravel()
    order = np.argsort(flat)[::-1][:6]
    for n in order:
        i, j = np.unravel_index(n, e.shape)
        print(
            f"    cell ({i:2d},{j:3d})  r={(i + 0.5) * dx * 1e3:6.2f} mm  "
            f"z={(j + 0.5) * dx * 1e3:7.2f} mm  TS_dS_energy = {e[i, j]:+.6e} J"
        )
    print(f"    sum over solid cells            = {float(np.sum(e)):+.6e} J")
    print(
        f"    sum over NON-solid cells        = "
        f"{float(np.sum(np.where(solid, 0.0, ds * cp_s * rhos * lb.TS_v_scale * V))):+.6e} J"
    )
    print()
    print("  LIVENESS (a green verdict needs these):")
    ts_ptp = float(ts1[solid].max() - ts1[solid].min())
    print(
        f"    TS field non-uniform on the solid: ptp = {ts_ptp:.2f} K "
        f"({'OK' if ts_ptp > 1.0 else 'DEAD FIELD'})"
    )
    print(
        f"    dE_solid non-zero: {abs(dE_s) > 1e-9} ({'OK' if abs(dE_s) > 1e-9 else 'NO TRANSFER'})"
    )
    print(
        f"    area identity: |sum(S/V)V - 4 pi R^2| / 4 pi R^2 = "
        f"{abs(float(np.sum(sv * V)) - area) / area:.3e}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

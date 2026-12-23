"""ax 热解腿在「体积投影 OFF」下的产气收支探针（压力台账 ON/OFF 两臂）。

Role:
    Step ONE real axisymmetric pyrolysis leg by hand (``SimulationRunner`` build +
    manual ``lb.step()``, mode="verify" bookkeeping) and, every ``--every`` steps,
    record THREE gas books for the same flow field:

      (1) ``carrier`` book — the book the MASS SOURCE actually writes into.
          The injector turns the chemistry's net gas production ``drho`` [kg/m3
          per step] into a lattice density increment ``drho/rho_g``; that is only
          consistent if the lattice density is read as a RELATIVE gas density
          ``rho_gas = rho_lat * rho_ref(T)`` with ``rho_ref = P0/(R T)``.  This
          book is expected to close if the source is handled consistently.
      (2) ``eos`` book — the book the PRESSURE LEDGER publishes.
          ``rho_gas = p_abs/(R T)`` with ``p_abs = P0 + k(rho_lat-1)``,
          ``k = rho_ref,0 u_ref^2/3``.  Physically sized, so ``k`` is ~1e6 times
          smaller than ``P0``: the ledger's pressure is the DYNAMIC pressure and
          this book does NOT see the injected mass (that is the point of the
          experiment, not a bug in the probe).
      (3) ``lattice`` book — ``Σ (rho_lat-1) rho_ref(T) V``: the pseudo-density
          the LBM's own continuity equation carries (pseudo-acoustic variable).

    Books: ``produced`` (cumulative ``Σ drho V``), ``influx`` / ``outflux``
    (top/bottom z-face flux, radial rings ``A_i = 2π r_i dx``), ``stored`` and
    ``balance = stored - stored0 - (produced + influx - outflux)``.

Callers:
    Ad hoc only (``python scripts/experiments/ax_projection_off_gas_mass_balance.py
    run <config> <steps> …``); readings in
    ````.
    Not a pytest gate: one solver per process (R60).

Usage::

    python scripts/experiments/ax_projection_off_gas_mass_balance.py run \
        configs/park_macro_ax_m3_688_asphere_dry_ofgeom_h300_openz.yaml 6000 \
        --pressure-evolution on --out _tmp/mbal_on.json [--every 500] [--t-ref 305]
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import sys

import numpy as np

LOG = logging.getLogger("ax_projection_off_mass_balance")
P0_DEFAULT = 101325.0


def _books(lb):
    """Cell volumes [m3], z-face ring areas [m2] and the step [s]."""
    nr = int(lb.nr)
    dx = float(lb.dx)
    dt = float(lb.dt)
    rm = (np.arange(nr, dtype=np.float64) + 0.5) * dx
    vol = 2.0 * math.pi * rm * dx * dx          # [m3] per (i, j) cell, dz = dx
    area = 2.0 * math.pi * rm * dx              # [m2] per radial ring
    return vol[:, None], area, dt


def _state(lb):
    rho = np.asarray(lb.rho.to_numpy(), np.float64)
    tf = lb.TF
    T = float(tf.v_ref) + np.asarray(tf.S.to_numpy(), np.float64) * float(tf.v_scale)
    return rho, T


def _books_arrays(lb, rho, T, p0, r_mix, u_ref, affine):
    """Three consistent mass books, all as mass-density fields [kg/m3] or
    dimensionless lattice mass, plus the absolute-pressure field.

    ``lattice``   = rho_L (dimensionless).  The LBM's OWN conserved density:
                    momentum injection adds ``drho_L`` to it and streaming +
                    boundary fluxes move it, so this book must close on
                    ``sum(drho_L * V)`` to round-off if the injector book is
                    self-consistent, whatever the EOS says.
    ``physical``  = rho_L * rho_g(T) [kg/m3].  What the gas in the box actually
                    weighs once the EOS is applied; its balance additionally
                    carries a compressibility/thermal term, so it is reported
                    as a diagnostic, not as a closure target.
    ``eos``       = rho_g(T) [kg/m3] (what the source conversion divides by).

    The affine slope is the LOCAL-temperature one, ``k(T) = P0/(R_mix T) u_ref^2/3``
    -- the same density the injector divides by (fix; a frozen
    ``T_ref`` slope disagreed by ``T/T_ref``).
    """
    T = np.maximum(np.asarray(T, dtype=np.float64), 1.0)
    k_cell = (p0 / (r_mix * T)) * (u_ref ** 2) / 3.0
    p_abs = p0 + k_cell * (rho - 1.0) if affine else p0 * rho
    p_abs = np.maximum(p_abs, 1.0)
    rho_g = p_abs / np.maximum(r_mix * T, 1.0)
    field = getattr(lb, "_p_rho_g", None)
    seeded = getattr(lb, "_p_seeded", None)
    if field is not None and seeded is not None and int(seeded[None]) > 0:
        rho_g = np.maximum(np.asarray(field.to_numpy(), np.float64), 1.0e-30)
    pfield = getattr(lb, "_p_abs", None)
    if pfield is not None and seeded is not None and int(seeded[None]) > 0:
        p_abs = np.asarray(pfield.to_numpy(), np.float64)
    return ({"lattice": rho, "physical": rho * rho_g, "eos": rho_g},
            p_abs, rho_g)


def _flux(mass_density, v, area, j, dx, dt):
    """Mass crossing the z face of layer ``j`` during one step [kg]."""
    uz = v[:, j, 1] * (dx / dt)                   # physical [m/s]
    return float(np.sum(mass_density[:, j] * uz * area) * dt)


def _species_totals(lb, vol):
    """Raw integrals of every species field over the cell volumes (book units)."""
    out = {}
    for sp in getattr(lb, "species", None) or []:
        try:
            out[sp.name] = float(np.sum(np.asarray(sp.S.to_numpy(), np.float64) * vol))
        except Exception:  # noqa: BLE001 — a missing species field must not kill the book
            continue
    return out


def _override_porous(cfg, porous_model, darcy_value):
    """Rewrite the porous lane of every declared solid zone (PROBE knob).

    The high-resistance arms need the SAME case with a different drag lane
    (``porousModel`` / ``darcy``), so the override happens on the loaded config
    instead of on a second YAML file: every other key of the leg stays
    bit-identical, which is what makes the arms comparable.

    ``initialCondition.solid`` is a map of zone name -> zone dict; only the
    zones that actually declare a porous lane are touched (a zone without
    ``porousModel``/``darcy`` is left alone, so the loader's own "porosity
    declared but no porousModel" warning keeps its meaning).
    """
    solid = (cfg.get("initialCondition") or {}).get("solid") or {}
    touched = []
    for name, zone in solid.items():
        if not isinstance(zone, dict):
            continue
        if "porousModel" not in zone and "darcy" not in zone:
            continue
        if porous_model is not None:
            zone["porousModel"] = porous_model
        if darcy_value is not None:
            zone["darcy"] = float(darcy_value)
        touched.append(name)
    if not touched:
        raise ValueError(
            "ax_projection_off_gas_mass_balance: no porous zone declares "
            "porousModel/darcy, so --porous-model/--darcy have nothing to "
            "override (check initialCondition.solid)."
        )
    LOG.info("probe: porous lane overridden on zone(s) %s: porousModel=%s darcy=%s",
             ",".join(touched), porous_model, darcy_value)
    return touched


def _run(config_path, steps, pressure, out_path, every, pressure_momentum, t_ref,
         hot_ic=0.0, projection="off", no_birth_enthalpy=False,
         zero_delta_h=False, porous_model=None, darcy_value=None):
    from LBM.config import load_config
    from LBM.run.runner import SimulationRunner, _species_mass_totals

    cfg = load_config(config_path)
    dt_cfg = float(cfg["timeControl"].get("DT", 1.0))
    cfg.setdefault("timeControl", {})["steps"] = int(steps)
    cfg["timeControl"]["endTime"] = steps * dt_cfg
    basic = cfg.setdefault("basic", {})
    if projection == "off" and basic.get("pyroVolumeProjection"):
        raise ValueError(
            "ax_projection_off_gas_mass_balance: config declares "
            "basic.pyroVolumeProjection: true — pass --projection on to run it "
            "as reference, or pick another leg."
        )
    if projection == "on":
        basic["pyroVolumeProjection"] = True
        basic.setdefault("pyroVolumeProjectionDemand", "source")
        basic.setdefault("pyroVolumeProjectionIters", 300)
        basic["pyroVolumeExpansion"] = False
        basic["pyroVolumeProjectionMobility"] = False
        LOG.info("projection forced ON (demand=source, 300 Jacobi) — reference arm")
    else:
        basic["pyroVolumeProjection"] = False
    if pressure == "on":
        basic["pressureEvolution"] = True
        basic["pressureSourceMomentum"] = pressure_momentum
    else:
        basic["pressureEvolution"] = False
        basic.pop("pressureSourceMomentum", None)
    flow = cfg.setdefault("flowProperties", {})
    gas = dict(flow.get("gasState") or {})
    gas.setdefault("referencePressure", P0_DEFAULT)
    gas.setdefault("referenceTemperature", float(t_ref))
    flow["gasState"] = gas
    if hot_ic > 0.0:
        th = cfg.setdefault("initialCondition", {}).setdefault("thermal", {})
        for key in ("T", "TF", "TS"):
            th[key] = float(hot_ic)
        LOG.info("hot start: initialCondition.thermal T/TF/TS = %.1f K", hot_ic)
    out = cfg.setdefault("outputControl", {})
    out.setdefault("vtk", {})["interval"] = 1.0e12
    out.setdefault("checkpoint", {})["enabled"] = False
    if "sampling" in cfg:
        cfg["sampling"]["interval"] = 1.0e12
    basic["name"] = f"{basic.get('name', 'case')}_mbal_{pressure}"
    if no_birth_enthalpy:
        basic["pyroMassSourceEnthalpy"] = False
        LOG.info("probe: pyroMassSourceEnthalpy = false")
    if zero_delta_h:
        for rxn in ((cfg.get("chemicalProperties") or {}).get("reactions") or []):
            rxn["deltaH"] = 0.0
        LOG.info("probe: every reaction deltaH = 0 (source still injects mass)")
    if porous_model is not None or darcy_value is not None:
        _override_porous(cfg, porous_model, darcy_value)

    runner = SimulationRunner(cfg, LOG)
    runner.mode = "verify"            # no VTK / checkpoint / sampling, like run()
    runner._t_start = __import__("time").time()
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    lb.init_simulation()
    if getattr(lb, "chemistry", False):
        lb.mass0_groups = _species_mass_totals(lb)

    p0 = float(gas["referencePressure"])
    r_mix = float(getattr(lb, "_gas_R", 0.0) or 0.0)
    t_ref = float(gas["referenceTemperature"])
    vol, area, dt = _books(lb)
    dx = float(lb.dx)
    u_ref = dx / dt
    # The map's slope follows the LOCAL temperature (P0/(R_mix T)); k_ref below
    # is only a logging/diagnostic scale at the declared reference temperature.
    affine_k = (p0 / (r_mix * t_ref)) * u_ref ** 2 / 3.0
    LOG.info("books: p0=%.1f Pa R_mix=%.4f T_ref=%.1f K dx=%.4f dt=%.4f s "
             "u_ref=%.4f m/s k(T_ref)=%.6e Pa per lattice rho (slope is local-T)",
             p0, r_mix, t_ref, dx, dt, u_ref, affine_k)

    rho, T = _state(lb)
    books, p_abs, rho_g = _books_arrays(lb, rho, T, p0, r_mix, u_ref,
                                        pressure == "on")
    stored0 = {k: float(np.sum(arr * vol)) for k, arr in books.items()}
    acc = {"produced": 0.0,          # lattice mass injected, sum(drho_L * V)
           "produced_phys": 0.0,     # same in kg (x rho_g at the report step)
           "influx": {k: 0.0 for k in stored0},
           "outflux": {k: 0.0 for k in stored0}}
    wood0 = None
    species0 = _species_totals(lb, vol)
    series = []
    # Face fluxes are sampled at the report cadence (``--every`` steps) and
    # integrated with that interval: the thermal/flow fields vary on a much
    # slower scale than one step on this leg, so this keeps the book honest
    # without a per-step host readback (which would dominate the step cost).
    flux_rate = {"influx": {k: 0.0 for k in stored0},
                 "outflux": {k: 0.0 for k in stored0}}

    for step in range(int(steps)):
        runner._apply_ramps(lb)
        lb.step()
        drho = np.asarray(lb.drho.to_numpy(), np.float64)
        acc["produced"] += float(np.sum(drho * vol))
        if step % every == 0 or step == steps - 1:
            rho, T = _state(lb)
            books, p_abs, rho_g = _books_arrays(lb, rho, T, p0, r_mix, u_ref,
                                                pressure == "on")
            v = np.asarray(lb.v.to_numpy(), np.float64)
            for name, md in books.items():
                flux_rate["influx"][name] = _flux(md, v, area, 0, dx, dt)
                flux_rate["outflux"][name] = _flux(md, v, area, -1, dx, dt)
                span = (step - series[-1]["step"]) if series else step
                if span > 0:
                    acc["influx"][name] += flux_rate["influx"][name] * span
                    acc["outflux"][name] += flux_rate["outflux"][name] * span
            acc["produced_phys"] = acc["produced"] * float(np.mean(rho_g))
        if wood0 is None and getattr(lb, "chemistry", False) and getattr(lb, "species", None):
            wood0 = float(np.sum(np.asarray(lb.species[0].S.to_numpy(), np.float64) * vol))
        if (step % every == 0 or step == steps - 1) and step > 0:
            stored = {k: float(np.sum(arr * vol)) for k, arr in books.items()}
            bal = {k: stored[k] - stored0[k]
                   - (acc["produced"] + acc["influx"][k] - acc["outflux"][k])
                   for k in stored}
            row = {"step": step, "t": step * dt,
                   "produced_lat": acc["produced"],
                   "influx_lat": acc["influx"]["lattice"],
                   "outflux_lat": acc["outflux"]["lattice"],
                   "stored_lat": stored["lattice"],
                   "balance_lat": bal["lattice"],
                   "stored_phys_kg": stored["physical"],
                   "balance_phys_kg": bal["physical"],
                   "rho_gas_min": float(rho_g.min()),
                   "rho_gas_max": float(rho_g.max()),
                   "rho_lat_min": float(rho.min()),
                   "rho_lat_max": float(rho.max()),
                   "u_max_lu": float(np.abs(v).max()),
                   "T_min": float(T.min()), "T_max": float(T.max()),
                   "drho_max": float(np.abs(drho).max()),
                   "species": _species_totals(lb, vol)}
            row["p_abs_min"] = float(p_abs.min())
            row["p_abs_max"] = float(p_abs.max())
            k_cell = (p0 / (r_mix * np.maximum(T, 1.0))) * (u_ref ** 2) / 3.0
            residual = float(np.abs(p_abs - (p0 + k_cell * (rho - 1.0))).max())
            row["affine_residual_pa"] = residual
            series.append(row)
            # Long runs (10^5 steps) must leave a trail even if the tail NaNs:
            # one JSONL row per report point, next to the final JSON.
            with open(str(out_path) + ".series.jsonl", "a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            LOG.info("step %6d t=%8.2f s prod_lat=%.4e out_lat=%.3e "
                     "bal_lat=%.3e bal_phys=%.3e u_max=%.4f T=[%.1f,%.1f] drho=%.2e",
                     step, step * dt, acc["produced"], acc["outflux"]["lattice"],
                     bal["lattice"], bal["physical"], row["u_max_lu"],
                     row["T_min"], row["T_max"], row["drho_max"])

    rho, T = _state(lb)
    books, p_abs, rho_g = _books_arrays(lb, rho, T, p0, r_mix, u_ref,
                                        pressure == "on")
    stored = {k: float(np.sum(arr * vol)) for k, arr in books.items()}
    bal = {k: stored[k] - stored0[k]
           - (acc["produced"] + acc["influx"][k] - acc["outflux"][k]) for k in stored}
    wood1 = None
    if getattr(lb, "chemistry", False) and getattr(lb, "species", None):
        wood1 = float(np.sum(np.asarray(lb.species[0].S.to_numpy(), np.float64) * vol))
    payload = {
        "config": str(config_path), "steps": int(steps), "dt": dt,
        "pressure_evolution": pressure,
        "pressure_source_momentum": bool(basic.get("pressureSourceMomentum", False)),
        "projection": projection,
        "hot_ic_K": float(hot_ic),
        "affine_k_pa_per_lattice_rho": affine_k,
        "affine_k_note": "k(T) = P0/(R_mix T) u_ref^2/3 is LOCAL-T; the value "
                         "stored here is k at the declared reference temperature "
                         "for logging only",
        "gas_state": {"referencePressure": p0, "R_mix": r_mix,
                      "referenceTemperature": t_ref},
        "final": {
            "produced_lattice_mass": acc["produced"],
            "produced_phys_kg_est": acc["produced_phys"],
            "influx": acc["influx"], "outflux": acc["outflux"],
            "stored0": stored0, "stored": stored,
            "balance": bal,
            "balance_rel_to_produced": {
                k: (bal[k] / acc["produced"]) if acc["produced"] else float("nan")
                for k in bal},
        },
        "wood_book": {"wood0": wood0, "wood1": wood1,
                      "wood_delta": (wood1 - wood0) if (wood0 is not None and wood1 is not None) else None},
        "species_book": {"initial": species0, "final": _species_totals(lb, vol)},
        "series": series,
    }
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=1)
    LOG.info("FINAL steps=%d prod_lat=%.6e out_lat=%.4e bal_lat=%.3e (%.3g%%) "
             "bal_phys=%.3e kg  stored_phys=%.6e kg",
             steps, acc["produced"], acc["outflux"]["lattice"], bal["lattice"],
             100.0 * bal["lattice"] / acc["produced"] if acc["produced"] else float("nan"),
             bal["physical"], stored["physical"])
    finite = all(math.isfinite(v) for v in
                 [acc["produced"], stored["lattice"], bal["lattice"],
                  bal["physical"]])
    print(f"[mbal] pressure_evolution={pressure} projection={projection} "
          f"hot_ic={hot_ic:g} steps={steps} "
          f"prod_lat={acc['produced']:.6e} out_lat={acc['outflux']['lattice']:.4e} "
          f"bal_lat={bal['lattice']:.3e} bal_phys={bal['physical']:.3e} kg "
          f"stored_phys={stored['physical']:.4e} kg -> {out_path}")
    return 0 if finite else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("config")
    run_p.add_argument("steps", type=int)
    run_p.add_argument("--pressure-evolution", choices=("on", "off"), default="on")
    run_p.add_argument("--pressure-source-momentum", action="store_true", default=True)
    run_p.add_argument("--no-source-momentum", dest="pressure_source_momentum",
                       action="store_false")
    run_p.add_argument("--out", required=True)
    run_p.add_argument("--every", type=int, default=500)
    run_p.add_argument("--t-ref", type=float, default=305.0,
                       help="gasState.referenceTemperature [K] (affine anchor; "
                            "305 K = the leg's own initial temperature)")
    run_p.add_argument("--hot-ic", type=float, default=0.0,
                       help="stamp initialCondition.thermal T/TF/TS [K]; 0 = keep "
                            "the leg's own IC (305 K).  This is a PROBE knob that "
                            "turns the devolatilization source on at t=0.")
    run_p.add_argument("--no-birth-enthalpy", action="store_true")
    run_p.add_argument("--zero-deltah", action="store_true")
    run_p.add_argument("--projection", choices=("on", "off"), default="off",
                       help="pyroVolumeProjection: off = the format under test; "
                            "on = historical reference arm (300 Jacobi, demand=source)")
    run_p.add_argument("--porous-model", choices=("darcy", "darcy-high",
                                                   "darcyForchheimer"),
                       default=None,
                       help="PROBE knob: rewrite initialCondition.solid.*."
                            "porousModel on every porous zone (drag lane)")
    run_p.add_argument("--darcy", type=float, default=None,
                       help="PROBE knob: rewrite initialCondition.solid.*.darcy "
                            "[1/m^2] (Darcy coefficient)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return _run(args.config, args.steps, args.pressure_evolution, args.out,
                args.every, args.pressure_source_momentum, args.t_ref,
                args.hot_ic, args.projection, args.no_birth_enthalpy,
                args.zero_deltah, args.porous_model, args.darcy)


if __name__ == "__main__":
    sys.exit(main())

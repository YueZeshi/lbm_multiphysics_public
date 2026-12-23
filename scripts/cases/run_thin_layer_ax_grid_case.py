"""Run one axisymmetric thin-layer pyrolysis grid case and save diagnostics."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from LBM.app import execute_sampling, setup_sampling
from LBM.run.runner import SimulationRunner

SPECIES = ("wood", "intermediate", "char", "tar", "syngas")


def _field_for_species(lb, name: str):
    idx = lb.specieName.index(name)
    sp = lb.species[idx]
    return sp, sp.S.to_numpy()


def _ring_weights(lb) -> np.ndarray:
    r = lb.r_field.to_numpy().astype(np.float64)
    return 2.0 * np.pi * r[:, None] * lb.dx**2


def _species_mass(lb, name: str, weights: np.ndarray) -> float:
    sp, values = _field_for_species(lb, name)
    if not sp.fix:
        specie_idx = lb.specieName.index(name)
        nonfix_idx = lb._nonfix_sp_idx.index(specie_idx)
        # The transported absolute concentration is phi=sum(H_q)/r. Ring
        # integration therefore reduces exactly to sum(H_q)*2*pi*dx^2.
        return float(
            sum(field.to_numpy().sum() for field in lb.sp_g_comp[nonfix_idx])
            * 2.0
            * np.pi
            * lb.dx**2
        )
    return float(np.sum(values * weights))


def _temperature(lb, field, index: tuple[int, int], solid: bool) -> float:
    raw = float(field[index])
    proxy = lb.TS if solid else lb.TF
    return float(proxy.get_physical_value(raw))


def _read_escaped(samplers) -> dict[str, float]:
    """Read right-outlet cumulative histories for reporting only."""
    escaped: dict[str, float] = {"tar": 0.0, "syngas": 0.0}
    for sampler in samplers:
        if sampler["type"] != "outlet_flux":
            continue
        path = Path(sampler["path"])
        if not path.exists():
            continue
        with path.open(newline="", encoding="utf-8") as handle:
            rows = [row for row in csv.reader(handle) if row and not row[0].startswith("#")]
        if len(rows) < 2:
            continue
        try:
            cumulative = float(rows[-1][2])
        except (ValueError, IndexError):
            continue
        escaped[sampler["field_expr"].split(".")[0]] = cumulative
    return escaped


def _axial_escaped_from_ledgers(lb) -> dict[str, float]:
    """Return signed net mass through both axial end faces from H ledgers."""
    scale = 2.0 * np.pi * lb.dx**2
    escaped: dict[str, float] = {}
    for name in ("tar", "syngas"):
        specie_idx = lb.specieName.index(name)
        nonfix_idx = lb._nonfix_sp_idx.index(specie_idx)
        face_h = lb.sp_boundary_H[nonfix_idx].to_numpy().astype(np.float64)
        escaped[name] = float((face_h[2] + face_h[3]) * scale)
    return escaped


def _crossing_time(times: list[float], values: list[float], target: float) -> float | None:
    for index, value in enumerate(values):
        if value < target:
            continue
        if index == 0:
            return times[0]
        x0, x1 = values[index - 1], value
        t0, t1 = times[index - 1], times[index]
        if x1 == x0:
            return t1
        return t0 + (target - x0) * (t1 - t0) / (x1 - x0)
    return None


def run_case(
    config_path: Path,
    out_dir: Path,
    seconds: float | None,
    diag_interval: float,
    flux_interval: float,
) -> dict:
    yaml = YAML(typ="safe")
    with config_path.open(encoding="utf-8") as handle:
        config = yaml.load(handle)

    out_dir.mkdir(parents=True, exist_ok=True)
    sampling_dir = out_dir / "sampling"
    config["sampling"] = {
        "output_dir": str(sampling_dir),
        "interval": flux_interval,
        "clear": True,
        "items": [
            {"type": "outlet_flux", "field": "tar.S", "name": "tar_outlet"},
            {"type": "outlet_flux", "field": "syngas.S", "name": "syngas_outlet"},
        ],
    }
    config["outputControl"]["vtk"]["interval"] = 10**12
    config["outputControl"]["snapshot"]["interval"] = 10**12

    logger = logging.getLogger(f"thin-grid:{config_path.stem}")
    logger.handlers.clear()
    logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(logging.INFO)

    runner = SimulationRunner(config, logger)
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    samplers = setup_sampling(config, lb, logger)

    weights = _ring_weights(lb)
    initial_mass = _species_mass(lb, "wood", weights)
    wood_field = _field_for_species(lb, "wood")[1]
    biomass_cells = np.argwhere(wood_field > 0.0)
    if biomass_cells.size == 0:
        raise RuntimeError("biomass zone is empty")

    z_mid = int(round(float(biomass_cells[:, 1].mean())))
    axis_index = (int(biomass_cells[:, 0].min()), z_mid)
    wall_rows = biomass_cells[biomass_cells[:, 1] == z_mid, 0]
    wall_index = (int(wall_rows.max()), z_mid)
    outlet_index = (0, lb.nz - 2)

    end_seconds = seconds if seconds is not None else float(config["timeControl"]["endTime"])
    n_steps = int(round(end_seconds / lb.dt))
    diag_steps = max(1, int(round(diag_interval / lb.dt)))
    csv_path = out_dir / "timeseries.csv"
    header = [
        "t_s", *SPECIES, "conversion", "char_mf", "TS_axis_K", "TS_wall_K",
        "TF_axis_K", "TF_outlet_K", "u_max_lu", "rho_min", "rho_max",
    ]

    times: list[float] = []
    conversions: list[float] = []
    peak_ts = -np.inf
    peak_ts_time = 0.0
    peak_ts_index = axis_index
    started = time.perf_counter()
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for step in range(n_steps):
            lb.step()
            execute_sampling(samplers, lb, lb.tLattice * lb.dt, lb.tLattice)
            due = step == 0 or (step + 1) % diag_steps == 0 or step + 1 == n_steps
            if not due:
                continue

            masses = {name: _species_mass(lb, name, weights) for name in SPECIES}
            conversion = 1.0 - masses["wood"] / initial_mass
            rho = lb.rho.to_numpy()
            ts_axis = _temperature(lb, lb.TS.S, axis_index, True)
            ts_wall = _temperature(lb, lb.TS.S, wall_index, True)
            tf_axis = _temperature(lb, lb.TF.S, axis_index, False)
            tf_outlet = _temperature(lb, lb.TF.S, outlet_index, False)
            velocity = lb.v.to_numpy()
            u_max = float(np.max(np.linalg.norm(velocity[..., :2], axis=-1)))
            ts_field = lb.TS.get_physical_value(lb.TS.S.to_numpy())
            biomass_ts = np.where(wood_field > 0.0, ts_field, -np.inf)
            local_peak_index = tuple(int(v) for v in np.unravel_index(
                int(np.argmax(biomass_ts)), biomass_ts.shape
            ))
            local_peak_ts = float(biomass_ts[local_peak_index])
            t_phys = float(lb.tLattice * lb.dt)
            if local_peak_ts > peak_ts:
                peak_ts = local_peak_ts
                peak_ts_time = t_phys
                peak_ts_index = local_peak_index
            times.append(t_phys)
            conversions.append(conversion)
            writer.writerow([
                f"{t_phys:.8e}", *(f"{masses[name]:.10e}" for name in SPECIES),
                f"{conversion:.10e}", f"{masses['char'] / initial_mass:.10e}",
                f"{ts_axis:.8e}", f"{ts_wall:.8e}", f"{tf_axis:.8e}",
                f"{tf_outlet:.8e}", f"{u_max:.8e}", f"{rho.min():.8e}",
                f"{rho.max():.8e}",
            ])
            handle.flush()
            if not np.all(np.isfinite(rho)) or not np.isfinite(u_max):
                raise RuntimeError(f"non-finite flow field at step {step + 1}")
            logger.info(
                "step=%d t=%.2fs X=%.5f TS_axis=%.1fK TS_wall=%.1fK u_max=%.4g",
                step + 1, t_phys, conversion, ts_axis, ts_wall, u_max,
            )

    elapsed = time.perf_counter() - started
    for sampler in samplers:
        if "file" in sampler:
            sampler["file"].close()

    final_masses = {name: _species_mass(lb, name, weights) for name in SPECIES}
    right_outlet = _read_escaped(samplers)
    escaped = _axial_escaped_from_ledgers(lb)
    product_total = sum(final_masses.values()) + sum(escaped.values())
    raw_mass_closure = product_total / initial_mass
    missing_mass = initial_mass - sum(final_masses.values()) - sum(escaped.values())
    box_total = sum(final_masses.values())
    conserved_escaped_total = max(0.0, initial_mass - box_total)
    escaped_ratio_total = max(0.0, escaped["tar"]) + max(0.0, escaped["syngas"])
    if escaped_ratio_total > 0.0:
        balanced_escaped = {
            name: conserved_escaped_total * max(0.0, escaped[name]) / escaped_ratio_total
            for name in ("tar", "syngas")
        }
    else:
        balanced_escaped = {"tar": 0.0, "syngas": conserved_escaped_total}
    rho = lb.rho.to_numpy()
    velocity = lb.v.to_numpy()
    tf = lb.TF.get_physical_value(lb.TF.S.to_numpy()).astype(np.float32)
    ts = lb.TS.get_physical_value(lb.TS.S.to_numpy()).astype(np.float32)
    fields_path = out_dir / "final_fields.npz"
    np.savez_compressed(
        fields_path,
        r=lb.r_field.to_numpy(),
        z=np.arange(lb.nz, dtype=np.float64) * lb.dx,
        TF=tf,
        TS=ts,
        wood=_field_for_species(lb, "wood")[1],
        char=_field_for_species(lb, "char")[1],
        tar=_field_for_species(lb, "tar")[1],
        syngas=_field_for_species(lb, "syngas")[1],
        rho=rho,
        vr=velocity[..., 0],
        vz=velocity[..., 1],
        solid=lb.solid.to_numpy(),
    )

    summary = {
        "config": str(config_path),
        "dx_m": float(lb.dx),
        "dt_s": float(lb.dt),
        "nr": int(lb.nr),
        "nz": int(lb.nz),
        "steps": n_steps,
        "physical_seconds": end_seconds,
        "wall_seconds": elapsed,
        "steps_per_second": n_steps / elapsed,
        "initial_wood_kg": initial_mass,
        "final_masses_kg": final_masses,
        "escaped_masses_kg": escaped,
        "right_outlet_masses_kg": right_outlet,
        "balanced_escaped_masses_kg": balanced_escaped,
        "raw_mass_closure": raw_mass_closure,
        "unresolved_mass_kg": missing_mass,
        "unresolved_mass_fraction": missing_mass / initial_mass,
        "mass_closure": raw_mass_closure,
        "conversion": 1.0 - final_masses["wood"] / initial_mass,
        "char_mf": final_masses["char"] / initial_mass,
        "tar_total_mf": (final_masses["tar"] + escaped["tar"]) / initial_mass,
        "syngas_total_mf": (final_masses["syngas"] + escaped["syngas"]) / initial_mass,
        "balanced_tar_total_mf": (
            final_masses["tar"] + balanced_escaped["tar"]
        ) / initial_mass,
        "balanced_syngas_total_mf": (
            final_masses["syngas"] + balanced_escaped["syngas"]
        ) / initial_mass,
        "peak_TS_K": float(peak_ts),
        "peak_TS_time_s": float(peak_ts_time),
        "peak_TS_index": [int(peak_ts_index[0]), int(peak_ts_index[1])],
        "peak_TS_r_m": float(lb.r_field[peak_ts_index[0]]),
        "peak_TS_z_m": float((peak_ts_index[1] + 0.5) * lb.dx),
        "t10_s": _crossing_time(times, conversions, 0.10),
        "t50_s": _crossing_time(times, conversions, 0.50),
        "t90_s": _crossing_time(times, conversions, 0.90),
        "t99_s": _crossing_time(times, conversions, 0.99),
        "u_max_lu": float(np.max(np.linalg.norm(velocity[..., :2], axis=-1))),
        "rho_min": float(rho.min()),
        "rho_max": float(rho.max()),
        "finite": bool(
            np.all(np.isfinite(rho))
            and np.all(np.isfinite(velocity))
            and np.all(np.isfinite(tf))
            and np.all(np.isfinite(ts))
        ),
        "fields": str(fields_path),
        "timeseries": str(csv_path),
    }
    with (out_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    logger.info("finished %.2fs physical time in %.1fs wall time", end_seconds, elapsed)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--diag-interval", type=float, default=0.5)
    parser.add_argument("--flux-interval", type=float, default=0.01)
    args = parser.parse_args()
    run_case(
        args.config.resolve(),
        args.out.resolve(),
        args.seconds,
        args.diag_interval,
        args.flux_interval,
    )


if __name__ == "__main__":
    main()

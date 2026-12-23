"""Role: Offline reference runs behind the registry cases ``V1.1``-``V1.6``.

Callers:
    ``python scripts/experiments/lbdem_reference.py --case V1.1`` (one registry case),
    ``--all`` (the six P0 cases) and ``scripts/experiments/lbdem_acceptance.py --judge
    V1.1 --result <result.json>``, which is the only component allowed to emit a
    verdict.  This runner reports numbers; the judge decides (R16).

The V1 analytic legs are measured against the sphere series
``theta(xi, Fo) = (2/(pi xi)) * sum_k (-1)^(k+1)/k * exp(-k^2 pi^2 Fo) * sin(k pi xi)``
(Carslaw & Jaeger Eq. 9.3(7), step change of the surface temperature).  A numerical
cell carries the **volume average** over ``[r_i, r_{i+1}]`` (see
``src/LBM/particle1d/model.py``), so the exact solution is evaluated as the same
volume average with 48-node Gauss-Legendre quadrature.  Comparing against point
values instead charges the half-cell boundary layer as scheme error.

Leg definitions live here, not in the registry: the registry pins the parameters,
the runner owns *how* each leg is run, and the result records the grid and the time
step per leg so a reader can re-run one leg by hand.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import yaml

# ``lbdem_acceptance.py --validate/--emit-template/--judge`` write machine-readable stdout and
# import this module for ``evaluate``, so the Taichi banner behind the V1 legs must not decorate
# that stream.  The switch is read once, at ``import taichi``, hence it precedes the solver import.
os.environ.setdefault("ENABLE_TAICHI_HEADER_PRINT", "false")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from lbdem_anchors import (  # noqa: E402,F401  (re-exported: the judge calls ``evaluate``)
    evaluate,
    exact_energy_fraction,
    exact_theta_center,
    exact_theta_point,
)

from LBM.particle1d import (  # noqa: E402
    KineticsScheme,
    Particle1D,
    Particle1DConfig,
    radial_grid,
    read_chemical_properties,
)

PARK_YAML = REPO_ROOT / "configs" / "park_macro_ax_m3_688_asphere_dry_ofgeom_h300_ofalign_kt.yaml"
REGISTRY = REPO_ROOT / "scripts" / "experiments" / "lbdem_cases.yaml"
EVIDENCE_DIR = REPO_ROOT / "tests" / "docs" / "experiments" / "lbdem_v1_results"

RADIUS_M = 0.0127
T_INIT_K = 305.0
K_S_W_MK = 0.25
CP_S_J_KG_K = 2400.0
RHO_S_KG_M3 = 630.0
ALPHA_M2_S = K_S_W_MK / (RHO_S_KG_M3 * CP_S_J_KG_K)

#: Biot number of the Dirichlet legs: ``h`` is made large enough that the surface
#: cell sits on the prescribed temperature to round-off (``Bi = 1e9``).
DIRICHLET_BI = 1.0e9
#: Time step of the analytic legs.  The backward-Euler error at ``Fo = 0.2`` is
#: ``0.08 %`` of ``dT0`` here, i.e. inside the ``1 %`` band, and the order legs use
#: their own smaller step because the temporal offset must not dominate.
DT_ANALYTIC_S = 0.5
DT_ORDER_S = 0.2
T_END_V15_S = 300.0  # long enough for the reaction heat to beat the surface clamp (Fo = 0.31)
#: Convective closure of the chemistry legs (``h = 300`` on ``R = 1.27 cm`` is
#: ``Bi = 2.0``: thermally thick, so the 1D conduction part is exercised).
H_CONVECTIVE_W_M2K = 300.0

_GAUSS_ORDER = 48


# ------------------------------------------------------------- exact cell averages
def _cell_edges(n_cells: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, n_cells + 1)


def exact_theta_cells(n_cells: int, fo: float) -> np.ndarray:
    """Volume average of the exact solution over each ``(n_cells,)`` shell."""
    nodes, weights = np.polynomial.legendre.leggauss(_GAUSS_ORDER)
    edges = _cell_edges(n_cells)
    lo, hi = edges[:-1, None], edges[1:, None]
    xi = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
    w = 0.5 * (hi - lo) * weights
    theta = exact_theta_point(xi, fo)
    return (theta * xi**2 * w).sum(axis=1) / (xi**2 * w).sum(axis=1)


def _shell_volume_fractions(n_cells: int) -> np.ndarray:
    f = _cell_edges(n_cells)
    volume = f[1:] ** 3 - f[:-1] ** 3
    return volume / volume.sum()


# --------------------------------------------------------------------- schemes
def _inert_scheme() -> KineticsScheme:
    """Single inert solid, no reaction: pure conduction."""
    properties = {"species": {"inert": {"type": "solid", "molemass": 100.0}}, "reactions": {}}
    return KineticsScheme.from_chemical_properties(properties)


def _park_properties(delta_h_j_kg: float | None = None) -> dict[str, Any]:
    """Park 2010 chemistry, optionally with every ``deltaH`` replaced (V1.5)."""
    properties = copy.deepcopy(read_chemical_properties(PARK_YAML))
    if delta_h_j_kg is not None:
        reactions = properties["reactions"]
        entries = reactions.values() if isinstance(reactions, dict) else reactions
        if not entries:
            raise ValueError(f"{PARK_YAML} declares no reaction whose deltaH could be overridden")
        for reaction in entries:
            reaction["deltaH"] = float(delta_h_j_kg)
    return properties


def _park_scheme(delta_h_j_kg: float | None = None) -> KineticsScheme:
    return KineticsScheme.from_chemical_properties(_park_properties(delta_h_j_kg))


def _config(n_cells: int, *, emissivity: float = 0.0, surface_mode: str = "robin") -> Particle1DConfig:
    return Particle1DConfig(
        k_s_W_mK=K_S_W_MK,
        cp_s_J_kgK=CP_S_J_KG_K,
        rho_s_kg_m3=RHO_S_KG_M3,
        n_cells=n_cells,
        emissivity=emissivity,
        T_init_K=T_INIT_K,
        surface_mode=surface_mode,
    )


def _advance(particle: Particle1D, dt_s: float, steps: int, **kwargs: Any) -> Particle1D:
    for _ in range(steps):
        particle.step(dt_s, **kwargs)
    return particle


# ------------------------------------------------------------------ V1 analytic
def _conduction(n_cells: int, fo: float, dt_s: float, t_surface_k: float) -> Particle1D:
    """Dirichlet leg: ``h`` large, exchange temperature equal to the wall."""
    h = DIRICHLET_BI * K_S_W_MK / RADIUS_M
    particle = Particle1D(_config(n_cells), _inert_scheme(), RADIUS_M)
    steps = int(round(fo * RADIUS_M**2 / ALPHA_M2_S / dt_s))
    return _advance(particle, dt_s, steps, T_gas_K=t_surface_k, h_W_m2K=h, T_wall_K=t_surface_k)


def _theta_of(particle: Particle1D, t_surface_k: float) -> np.ndarray:
    return (particle.state().T_K - t_surface_k) / (T_INIT_K - t_surface_k)


def _mean_theta(theta: np.ndarray) -> float:
    return float(np.sum(theta * _shell_volume_fractions(theta.size)))


def _signed_center_error(n_cells: int, fo: float, dt_s: float, t_surface_k: float) -> float:
    profile = _theta_of(_conduction(n_cells, fo, dt_s, t_surface_k), t_surface_k)
    return float(profile[0] - exact_theta_cells(n_cells, fo)[0])


def _signed_energy_error(n_cells: int, fo: float, dt_s: float, t_surface_k: float) -> float:
    number = 1.0 - _mean_theta(_theta_of(_conduction(n_cells, fo, dt_s, t_surface_k), t_surface_k))
    return float(number - exact_energy_fraction(fo))


def _conduction_metrics(n_cells: int, fo: float, dt_s: float, t_surface_k: float) -> dict[str, float]:
    particle = _conduction(n_cells, fo, dt_s, t_surface_k)
    theta = _theta_of(particle, t_surface_k)
    exact_cells = exact_theta_cells(n_cells, fo)
    xi_center = (np.arange(n_cells) + 0.5) / n_cells
    return {
        "max_abs_err_theta": float(np.max(np.abs(theta - exact_cells))),
        "T_center_rel_err": abs(theta[0] - exact_cells[0]),
        "T_r0p5_rel_err": abs(float(np.interp(0.5, xi_center, theta)) - float(exact_theta_point(0.5, fo)))
        / abs(float(exact_theta_point(0.5, fo))),
        "energy_fraction_rel_err": abs(
            (1.0 - _mean_theta(theta)) - exact_energy_fraction(fo)
        )
        / exact_energy_fraction(fo),
    }


def _richardson(errors: list[float]) -> float:
    coarse, medium, fine = errors
    return float(math.log2(abs((coarse - medium) / (medium - fine))))


# ------------------------------------------------------------------- V1.3 lumped
def _lumped_metrics() -> dict[str, float]:
    """V1.3: 1D sphere at ``Bi = 0.01`` against the lumped sphere ``theta = exp(-3 Bi Fo)``."""
    n_cells, fo, bi = 40, 1.0, 0.01
    h = bi * K_S_W_MK / RADIUS_M
    particle = Particle1D(_config(n_cells, emissivity=0.0), _inert_scheme(), RADIUS_M)
    steps = int(round(fo * RADIUS_M**2 / ALPHA_M2_S / DT_ANALYTIC_S))
    _advance(particle, DT_ANALYTIC_S, steps, T_gas_K=688.0, h_W_m2K=h, T_wall_K=688.0)
    theta_num = _mean_theta(_theta_of(particle, 688.0))
    theta_ref = math.exp(-3.0 * bi * fo)
    # theta = exp(-3 Bi Fo)  =>  Bi_eff = -ln(theta)/(3 Fo)
    bi_eff = -math.log(theta_num) / (3.0 * fo)
    return {"theta_rel_err": abs(theta_num - theta_ref) / theta_ref, "Bi_effective": bi_eff}


# --------------------------------------------------------------------- V1.4 mass
def _species_masses(particle: Particle1D) -> tuple[dict[str, float], dict[str, float]]:
    state = particle.state()
    volume = radial_grid(RADIUS_M, np.asarray(state.rho_i_kg_m3).shape[-1]).volume_m3
    rho = np.asarray(state.rho_i_kg_m3)
    solids = {name: float(np.sum(rho[i] * volume)) for i, name in enumerate(particle.scheme.solid_names)}
    fluids = {
        name: float(np.asarray(state.m_volatiles_kg)[i])
        for i, name in enumerate(particle.scheme.fluid_names)
    }
    return solids, fluids


def _pyrolysis_leg(n_cells: int, t_end_s: float, t_surface_k: float, dt_s: float) -> dict[str, Any]:
    particle = Particle1D(_config(n_cells, emissivity=0.0), _park_scheme(), RADIUS_M)
    solids0, _ = _species_masses(particle)
    steps = int(round(t_end_s / dt_s))
    _advance(particle, dt_s, steps, T_gas_K=t_surface_k, h_W_m2K=H_CONVECTIVE_W_M2K, T_wall_K=t_surface_k)
    solids, fluids = _species_masses(particle)
    ledger = particle.energy_ledger()
    m0 = ledger["initial_mass_kg"]
    consumed = solids0["wood"] - solids["wood"]
    products = (solids["intermediate"] + solids["char"]) + (fluids["tar"] + fluids["syngas"] + fluids["H2O"])
    return {
        "params": {"T_surface_K": t_surface_k, "t_end_s": t_end_s},
        "metrics": {
            "mass_closure_rel": abs(m0 - ledger["solid_mass_kg"] - ledger["volatile_mass_kg"]) / m0,
            "char_plus_tar_plus_gas_over_wood_rel": products / consumed,
        },
        "conversion": float(particle.state().conversion),
        "species": {"solid": solids, "fluid": fluids},
        "steps": steps,
    }


# ------------------------------------------------------------------- V1.5 deltaH
def _pyrolysis_center_temperature(
    delta_h_j_kg: float | None, dt_s: float, t_end_s: float = T_END_V15_S
) -> tuple[float, dict[str, float]]:
    scheme = _inert_scheme() if delta_h_j_kg is None else _park_scheme(delta_h_j_kg)
    particle = Particle1D(_config(40, emissivity=0.0), scheme, RADIUS_M)
    _advance(particle, dt_s, int(round(t_end_s / dt_s)), T_gas_K=873.0, h_W_m2K=H_CONVECTIVE_W_M2K, T_wall_K=873.0)
    ledger = particle.energy_ledger()
    residual = (
        ledger["internal_energy_J"]
        - _initial_internal_energy()
        - ledger["chemical_energy_J"]
        - ledger["surface_heat_J"]
        + ledger["outflow_enthalpy_J"]
    )
    scale = max(abs(ledger["surface_heat_J"]), abs(ledger["chemical_energy_J"]), 1.0)
    return float(particle.state().T_K[0]), {
        "energy_closure_rel": abs(residual) / scale,
        "surface_heat_J": ledger["surface_heat_J"],
        "chemical_energy_J": ledger["chemical_energy_J"],
    }


def _initial_internal_energy() -> float:
    volume = 4.0 / 3.0 * np.pi * RADIUS_M**3
    return CP_S_J_KG_K * RHO_S_KG_M3 * T_INIT_K * volume


# --------------------------------------------------------------------- V1.6 flux
def _flux_leg(q_surface_w_m2: float, t_end_s: float, dt_s: float) -> dict[str, Any]:
    particle = Particle1D(_config(40, surface_mode="flux"), _inert_scheme(), RADIUS_M)
    steps = int(round(t_end_s / dt_s))
    _advance(particle, dt_s, steps, q_surface_W_m2=q_surface_w_m2)
    ledger = particle.energy_ledger()
    area = 4.0 * np.pi * RADIUS_M**2
    q_number = ledger["surface_heat_J"] / (area * t_end_s)
    residual = (
        ledger["internal_energy_J"]
        - _initial_internal_energy()
        - ledger["chemical_energy_J"]
        - ledger["surface_heat_J"]
        + ledger["outflow_enthalpy_J"]
    )
    return {
        "params": {"q_surface_W_m2": q_surface_w_m2, "t_end_s": t_end_s},
        "metrics": {
            "q_surface_rel_err": abs(q_number - q_surface_w_m2) / abs(q_surface_w_m2),
            "energy_balance_rel": abs(residual) / abs(ledger["surface_heat_J"]),
        },
        "q_number_W_m2": q_number,
    }


# ------------------------------------------------------------------------ cases
def build_case(case_id: str) -> dict[str, Any]:
    """Run one registry case and return the ``result.json`` payload."""
    started = time.perf_counter()
    reference: dict[str, float] = {}
    floor: dict[str, float] = {}
    metrics: dict[str, float] = {}
    legs: list[dict[str, Any]] = []

    if case_id == "V1.1":
        reference = {"sphere_center_theta_Fo0p2": exact_theta_center(0.2)}
        for fo in (0.1, 0.5):
            legs.append(
                {
                    "name": f"fo{str(fo).replace('.', 'p')}_n40",
                    "params": {"Bi": DIRICHLET_BI, "Fo": fo, "n_cells": 40, "dt_s": DT_ANALYTIC_S},
                    "metrics": _conduction_metrics(40, fo, DT_ANALYTIC_S, 688.0),
                }
            )
        for n_cells in (20, 40, 80):
            legs.append(
                {
                    "name": f"n{n_cells}",
                    "params": {"Bi": DIRICHLET_BI, "Fo": 0.2, "n_cells": n_cells, "dt_s": DT_ANALYTIC_S},
                    "metrics": _conduction_metrics(n_cells, 0.2, DT_ANALYTIC_S, 688.0),
                }
            )
    elif case_id == "V1.2":
        reference = {"sphere_energy_fraction_Fo0p2": exact_energy_fraction(0.2)}
        center: list[float] = []
        energy: list[float] = []
        for n_cells in (20, 40, 80):
            center.append(_signed_center_error(n_cells, 0.2, DT_ORDER_S, 688.0))
            energy.append(_signed_energy_error(n_cells, 0.2, DT_ORDER_S, 688.0))
            legs.append(
                {
                    "name": f"n{n_cells}",
                    "params": {"Bi": DIRICHLET_BI, "Fo": 0.2, "n_cells": n_cells, "dt_s": DT_ORDER_S},
                    "metrics": {"center_error_theta": center[-1], "energy_error": energy[-1]},
                }
            )
        metrics = {"p_order_center": _richardson(center), "p_order_energy": _richardson(energy)}
    elif case_id == "V1.3":
        reference = {"lumped_theta_Bi0p01_Fo1p0": evaluate("lumped_theta_Bi0p01_Fo1p0")}
        metrics = _lumped_metrics()
        legs.append(
            {
                "name": "bi0p01",
                "params": {"Bi": 0.01, "Fo": 1.0, "n_cells": 40, "dt_s": DT_ANALYTIC_S},
                "metrics": dict(metrics),
            }
        )
    elif case_id == "V1.4":
        runs = [_pyrolysis_leg(n, 150.0, 873.0, 1.0) for n in (40, 80, 160)]
        for n, run in zip((40, 80, 160), runs):
            legs.append({"name": f"n{n}", "params": {**run["params"], "n_cells": n, "dt_s": 1.0}, "metrics": run["metrics"]})
        repeat = _pyrolysis_leg(80, 150.0, 873.0, 0.5)
        conversions = [run["conversion"] for run in runs]
        metrics = {
            "conversion_max_consecutive_pp": 100.0
            * max(abs(conversions[1] - conversions[0]), abs(conversions[2] - conversions[1]))
        }
        floor = {"conversion_max_consecutive_pp": 100.0 * abs(repeat["conversion"] - conversions[1])}
        metrics["conversion_max_consecutive_pp"] = float(metrics["conversion_max_consecutive_pp"])
    elif case_id == "V1.5":
        inert, _ = _pyrolysis_center_temperature(None, DT_ANALYTIC_S)
        endo, endo_ledger = _pyrolysis_center_temperature(500.0e3, DT_ANALYTIC_S)
        endo_fine, _ = _pyrolysis_center_temperature(500.0e3, 0.25)
        exo, exo_ledger = _pyrolysis_center_temperature(-500.0e3, DT_ANALYTIC_S)
        for name, delta_h, temperature in (("endo", 500.0, endo), ("exo", -500.0, exo)):
            ledger = endo_ledger if name == "endo" else exo_ledger
            legs.append(
                {
                    "name": name,
                    "params": {
                        "deltaH_kJ_per_kg": delta_h,
                        "t_end_s": T_END_V15_S,
                        "n_cells": 40,
                        "dt_s": DT_ANALYTIC_S,
                    },
                    "metrics": {
                        "dT_vs_inert_K": temperature - inert,
                        "energy_closure_rel": ledger["energy_closure_rel"],
                    },
                }
            )
        floor = {"dT_vs_inert_K": abs(endo - endo_fine)}
    elif case_id == "V1.6":
        run = _flux_leg(10000.0, 10.0, 0.1)
        legs.append({"name": "flux", "params": {**run["params"], "n_cells": 40, "dt_s": 0.1}, "metrics": run["metrics"]})
    else:  # pragma: no cover - argparse restricts the choices
        raise ValueError(f"unknown case {case_id!r}; expected V1.1..V1.6")

    return {
        "schema": 1,
        "case_id": case_id,
        "registry_version": _registry_version(),
        "tree": _tree_state(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "runner": "scripts/experiments/lbdem_reference.py",
        "wall_s": round(time.perf_counter() - started, 1),
        "reference": reference,
        "floor": floor,
        "metrics": metrics,
        "legs": legs,
    }


# ------------------------------------------------------------------- provenance
def _registry_version() -> str:
    registry = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))
    version = registry.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError(f"{REGISTRY} has no string 'version'")
    return version


def _tree_state() -> str:
    """``<branch>@<short sha>`` plus ``+dirty`` when tracked files are modified."""
    def git(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, encoding="utf-8", check=False
        ).stdout.strip()

    branch = git("rev-parse", "--abbrev-ref", "HEAD") or "unknown"
    sha = git("rev-parse", "--short", "HEAD") or "unknown"
    dirty = "" if not git("status", "--porcelain", "--untracked-files=no") else "+dirty"
    return f"{branch}@{sha}{dirty}"


def _resolve_out(out: Path | None) -> Path | None:
    """Resolve ``--out`` once: a relative path means relative to the repository root.

    Without this, ``--out _tmp/x`` writes to ``<cwd>/_tmp/x`` and the provenance line's
    ``relative_to(REPO_ROOT)`` raises ``ValueError`` (exit 1) *after* the JSON is written.
    """
    if out is None:
        return None
    return out if out.is_absolute() else REPO_ROOT / out


def _display_path(path: Path) -> str:
    """Repo-relative when the target is inside the tree, absolute otherwise.

    ``--out`` may legitimately point outside the repository (scratch disks, CI temp dirs);
    that must not turn a successful run into a crash.
    """
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path.resolve())


def _write(result: dict[str, Any], out: Path) -> Path:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", choices=[f"V1.{i}" for i in range(1, 7)])
    parser.add_argument("--all", action="store_true", help="run every V1 case")
    parser.add_argument("--out", type=Path, default=None, help="directory or explicit .json path")
    args = parser.parse_args(argv)

    cases = [f"V1.{i}" for i in range(1, 7)] if args.all else (args.case or [])
    if not cases:
        parser.error("give --case V1.x (repeatable) or --all")

    for case_id in cases:
        result = build_case(case_id)
        target = _resolve_out(args.out)
        if target is None:
            path = _write(result, EVIDENCE_DIR / f"{case_id}.json")
        elif target.suffix == ".json":
            path = _write(result, target)
        else:
            path = _write(result, target / f"{case_id}.json")
        print(f"{case_id}: {_summary(result)} -> {_display_path(path)}")
    return 0


def _summary(result: dict[str, Any]) -> str:
    """One ASCII line per case: the numbers a reviewer compares by eye."""
    parts = [f"wall={result['wall_s']}s"]
    for key, value in sorted(result["metrics"].items()):
        parts.append(f"{key}={value:.3e}")
    for leg in result["legs"]:
        for key, value in sorted(leg["metrics"].items()):
            if isinstance(value, float):
                parts.append(f"{leg['name']}.{key}={value:.3e}")
    for key, value in sorted(result["floor"].items()):
        parts.append(f"floor[{key}]={value:.3e}")
    return " ".join(parts)


if __name__ == "__main__":
    raise SystemExit(main())

"""Role: File and configuration I/O helpers for the offline particle model.

Callers: ``LBM.particle1d`` public API; ``scripts/experiments/particle1d_park_sweep.py``;
``tests/particle1d/test_park_center_temperature.py``.

``read_chemical_properties`` extracts the ``chemicalProperties`` block of a solver
YAML config without building a solver (no Taichi import).  ``save_npz`` / ``load_npz``
persist one :class:`~LBM.particle1d.model.Particle1DState`, so an offline sweep leaves
arrays on disk that a later gate can reload without re-running the model (R68).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from .model import Particle1DState

_STATE_KEYS = (
    "T_K",
    "rho_i_kg_m3",
    "radius_m",
    "mass_kg",
    "conversion",
    "T_surface_K",
    "q_surface_W",
    "m_volatiles_kg",
)


def read_chemical_properties(config_path: str | Path) -> dict[str, Any]:
    """Return the ``chemicalProperties`` mapping of a solver YAML config."""
    path = Path(config_path)
    if not path.is_file():
        raise ValueError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, Mapping):
        raise ValueError(f"{path}: top-level YAML is not a mapping")
    if "chemicalProperties" not in config:
        raise ValueError(f"{path}: missing required block 'chemicalProperties'")
    block = config["chemicalProperties"]
    if not isinstance(block, Mapping):
        raise ValueError(f"{path}: 'chemicalProperties' must be a mapping")
    return dict(block)


def save_npz(
    path: str | Path, state: Particle1DState, meta: Mapping[str, Any] | None = None
) -> Path:
    """Write one particle state (plus optional JSON metadata) to ``path``."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, np.ndarray] = {
        key: np.asarray(getattr(state, key)) for key in _STATE_KEYS
    }
    payload["meta"] = np.asarray(json.dumps(dict(meta or {}), sort_keys=True))
    np.savez_compressed(target, **payload)
    return target


def load_npz(path: str | Path) -> tuple[Particle1DState, dict[str, Any]]:
    """Read a state written by :func:`save_npz`."""
    with np.load(Path(path), allow_pickle=False) as data:
        missing = [key for key in _STATE_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"{path}: missing arrays {missing}")
        state = Particle1DState(**{key: np.asarray(data[key]) for key in _STATE_KEYS})
        meta = json.loads(str(data["meta"])) if "meta" in data.files else {}
    return state, dict(meta)

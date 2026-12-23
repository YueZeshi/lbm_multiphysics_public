"""Checkpoint payload of a DEM state (numpy only, no Taichi, no LBM).

Role:
    Serialise and validate the ``npz`` payload of a DEM checkpoint: the schema
    version, the dimension, the particle count and the eight state arrays. Kept
    free of Taichi so the on-disk format can be validated from a plain script
    and so the format stays independent of the field layout.
Callers:
    DEM._core.save, DEM._core.load
"""

import numpy as np

SCHEMA = 1
FIELDS = ("pos", "vel", "omega", "radius", "density", "mass", "active", "xi")
VECTOR_FIELDS = ("pos", "vel", "omega", "xi")


def write_state(path, *, ndim, n_active, time, dt, arrays):
    """Write one checkpoint; ``arrays`` must carry every name in :data:`FIELDS`."""
    missing = [name for name in FIELDS if name not in arrays]
    if missing:
        raise ValueError(f"DEM checkpoint is missing arrays: {missing}")
    payload = {
        "schema": np.int64(SCHEMA),
        "ndim": np.int64(int(ndim)),
        "n_active": np.int64(int(n_active)),
        "time": np.float64(float(time)),
        "dt": np.float64(float(dt)),
    }
    for name in FIELDS:
        payload[name] = np.asarray(arrays[name])
    with open(path, "wb") as handle:
        np.savez(handle, **payload)


def read_state(path, *, ndim, capacity):
    """Read and validate a checkpoint, padding the arrays up to ``capacity``.

    Raises ``ValueError`` on a schema or dimension mismatch (R16: never silently
    reinterpret a checkpoint written by another build).
    """
    with np.load(path) as data:
        missing = [name for name in ("schema", "ndim", "n_active") if name not in data]
        if missing:
            raise ValueError(f"DEM checkpoint is missing keys: {missing}")
        schema = int(data["schema"])
        if schema != SCHEMA:
            raise ValueError(f"unsupported DEM checkpoint schema {schema} (expected {SCHEMA})")
        stored_ndim = int(data["ndim"])
        if stored_ndim != int(ndim):
            raise ValueError(
                f"DEM checkpoint written for ndim={stored_ndim}, this system is ndim={ndim}"
            )
        count = int(data["n_active"])
        if count > capacity:
            raise ValueError(
                f"DEM checkpoint holds {count} particles, capacity is {capacity}"
            )
        arrays = {}
        for name in FIELDS:
            if name not in data:
                raise ValueError(f"DEM checkpoint is missing array {name!r}")
            block = np.asarray(data[name])
            if block.shape[0] < capacity:
                pad = capacity - block.shape[0]
                width = ((0, pad), (0, 0)) if block.ndim == 2 else (0, pad)
                block = np.pad(block, width)
            arrays[name] = block[:capacity]
        time = float(data["time"]) if "time" in data else 0.0
    return {"n_active": count, "time": time, "arrays": arrays}

"""Case-file lookup shared by the gates, the runner and the config tests.

Role:
    One place that knows where the DEM validation cases live and how to read
    their ``demModel`` block, so a gate and a CLI run cannot drift onto
    different files. Values are read through ``LBM.config.load_config`` (the
    repository's only loader), never with a local YAML parser.
Callers:
    tests/dem/_gates.py, tests/dem/run_benchmarks.py,
    tests/dem/test_dem_config_cases.py
"""

import json
from pathlib import Path

CASES_DIR = Path(__file__).resolve().parent / "cases"
MANIFEST = CASES_DIR / "manifest.json"


def manifest():
    data = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not data.get("cases"):
        raise ValueError(f"{MANIFEST} has no cases")
    return data


def keys():
    return sorted(manifest()["cases"])


def entry(key):
    cases = manifest()["cases"]
    if key not in cases:
        raise KeyError(f"unknown DEM case {key!r}; known: {sorted(cases)}")
    item = dict(cases[key])
    item.setdefault("ndim", 2)
    item.setdefault("gate", key)
    return item


def path(key):
    return CASES_DIR / entry(key)["case"]


def runtime():
    """CLI contract of the DEM runner (``{python}`` / ``{case}`` placeholders)."""
    data = manifest()
    run = dict(data.get("runtime") or {})
    run.setdefault("command", ["{python}", "-m", "DEM", "-c", "{case}"])
    run.setdefault("timeout_s", 900)
    return run


def case_doc(key):
    """Parse the case YAML with the repository loader (no schema validation)."""
    from tests.dem._api import read_case

    return read_case(path(key))


def dem_model(key):
    """Return the ``demModel`` mapping of one case, loud when it is absent."""
    doc = case_doc(key)
    model = doc.get("demModel")
    if not isinstance(model, dict):
        raise KeyError(f"{path(key)} has no demModel block")
    return model


def geometry(key):
    """Flatten the geometry the gates need from one case file."""
    model = dem_model(key)
    basic = case_doc(key).get("basic") or {}
    dim = int(basic.get("dimension", entry(key)["ndim"]))
    walls = model["walls"]["boundary"]
    if walls == "auto":
        # ``domain`` is a {min: [...], max: [...]} mapping, not a per-axis dict;
        # the old per-axis lookup raised KeyError on the first gate that ran.
        lower = model["domain"]["min"]
        upper = model["domain"]["max"]
        walls = {axis: (float(lower[i]), float(upper[i])) for i, axis in enumerate("xyz"[:dim])}
    injection = model["injection"][0]
    radius = injection["radius"]["min"], injection["radius"]["max"]
    return {
        "key": key,
        "ndim": dim,
        "dt": float(model["timeStep"]["dt"]),
        "domain": model["domain"],
        "walls": walls,
        "count": int(injection["count"]),
        "radius_min": float(radius[0]),
        "radius_max": float(radius[1]),
        "density": float(model["material"]["density"]),
        "material": dict(model["material"]),
        "restitution": float(model["material"]["restitution"]),
        "coupling": dict(model.get("coupling") or {}),
        "seed": int(model.get("seed", 0)),
    }

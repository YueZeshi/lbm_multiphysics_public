"""The YAML case files are a contract: one file, strict keys, both dimensions.

Role:
    Check the delivered cases against the declared ``demModel`` schema, prove
    the repository loader reads them, prove the CLI contract is absolute, and
    (once ``DEM`` exists) prove an unknown key is a loud failure.
Callers:
    pytest (fast lane; the CLI legs are ``slow``)
"""

import pytest

from tests.dem import _api, _cases
from tests.dem._pytest_support import REQUIRES_DEM

REQUIRED = {
    "maxParticles",
    "seed",
    "material",
    "gravity",
    "timeStep",
    "domain",
    "walls",
    "injection",
    "coupling",
    "output",
}
MATERIAL = {
    "density",
    "restitution",
    "friction",
    "rollingFriction",
    "normalStiffness",
    "tangentialStiffness",
}
TIMESTEP = {"dt", "substeps"}
WALLS = {"bc", "boundary"}
COUPLING = {"mode", "fluidDensity", "fluidViscosity", "sampleEvery"}
INJECTION = {"count", "radius", "region", "velocity", "packing"}
RADIUS = {"min", "max"}
OUTPUT = {"checkpoint"}


def _keys(mapping, expected, where):
    assert set(mapping) == expected, f"{where}: keys {sorted(set(mapping) ^ expected)} differ from {where}"


def test_manifest_declares_both_dimensions():
    keys = _cases.keys()
    assert len(keys) >= 2, keys
    dims = {_cases.entry(key)["ndim"] for key in keys}
    assert dims == {2, 3}, dims
    for key in keys:
        assert _cases.path(key).is_file(), _cases.path(key)


def test_every_case_fills_the_dem_model_contract():
    for key in _cases.keys():
        model = _cases.dem_model(key)
        _keys(model, REQUIRED, f"{key}.demModel")
        _keys(model["material"], MATERIAL, f"{key}.material")
        _keys(model["timeStep"], TIMESTEP, f"{key}.timeStep")
        _keys(model["walls"], WALLS, f"{key}.walls")
        _keys(model["coupling"], COUPLING, f"{key}.coupling")
        _keys(model["injection"][0], INJECTION, f"{key}.injection[0]")
        _keys(model["injection"][0]["radius"], RADIUS, f"{key}.injection[0].radius")
        _keys(model["output"], OUTPUT, f"{key}.output")


def test_case_values_are_physically_sane():
    for key in _cases.keys():
        item = _cases.entry(key)
        model = _cases.dem_model(key)
        ndim = int((_cases.case_doc(key).get("basic") or {}).get("dimension", item["ndim"]))
        assert ndim == item["ndim"]
        lo = model["domain"]["min"]
        hi = model["domain"]["max"]
        assert len(lo) == len(hi) == ndim
        assert all(b > a for a, b in zip(lo, hi)), (key, lo, hi)
        assert len(model["gravity"]) == ndim
        radius = model["injection"][0]["radius"]
        assert 0.0 < radius["min"] < radius["max"]
        assert int(model["injection"][0]["count"]) == int(model["maxParticles"])
        assert float(model["timeStep"]["dt"]) > 0.0
        assert model["material"]["density"] > 0.0
        assert 0.0 <= model["material"]["restitution"] <= 1.0
        assert 0.0 <= model["material"]["friction"]
        assert model["material"]["normalStiffness"] > 0.0
        assert model["coupling"]["mode"] in ("off", "one-way", "two-way")
        assert model["walls"]["bc"] in ("project", "open")
        assert model["timeStep"]["substeps"] == "auto" or int(model["timeStep"]["substeps"]) >= 1


def test_repository_loader_reads_the_cases():
    for key in _cases.keys():
        doc = _cases.case_doc(key)
        assert "demModel" in doc, key
        assert doc["basic"]["dimension"] == _cases.entry(key)["ndim"]


def test_cli_contract_is_absolute_and_uses_this_interpreter():
    runtime = _cases.runtime()
    assert "{case}" in " ".join(runtime["command"]), runtime
    case = _cases.path(_cases.keys()[0])
    argv = _api.case_command(case, runtime=runtime)
    assert argv[0].endswith(("python.exe", "python")) or "/python" in argv[0], argv
    assert str(case) in argv, argv
    assert "-c" in argv


def test_cli_command_is_absolute_after_case_substitution():
    argv = _api.case_command(_cases.path("dem_2d_packing"))
    assert all("{case}" not in part and "{python}" not in part for part in argv), argv


@REQUIRES_DEM
@pytest.mark.parametrize("block,where", [("top", "demModel"), ("material", "demModel.material")])
def test_unknown_dem_key_is_loud(block, where):
    """A typo must name the offending key, never fall back to a default (R16)."""
    model = {key: value for key, value in _cases.dem_model("dem_2d_packing").items()}
    if block == "top":
        model["bogusGateKey"] = 1
    else:
        model["material"] = dict(model["material"], bogusGateKey=1)
    model["injection"] = [dict(entry) for entry in model["injection"]]
    with pytest.raises(ValueError, match="bogusGateKey") as err:
        _api.parse_dem_model(model, dimension=2)
    assert where in str(err.value), str(err.value)


@REQUIRES_DEM
def test_unknown_enum_value_is_loud():
    model = dict(_cases.dem_model("dem_2d_packing"))
    model["coupling"] = dict(model["coupling"], mode="semi-two-way")
    with pytest.raises(ValueError, match="semi-two-way"):
        _api.parse_dem_model(model, dimension=2)


@REQUIRES_DEM
@pytest.mark.slow
def test_cases_run_end_to_end(tmp_path):
    if not _api.dem_cli_available():
        pytest.skip("DEM has no `python -m DEM` entry (contract requires one)")
    runtime = _cases.runtime()
    for key in _cases.keys():
        case = _cases.path(key)
        code, stdout, stderr = _api.run_case(case, runtime=runtime, cwd=tmp_path)
        assert code == 0, f"{key} exit {code}\n{stdout}\n{stderr}"

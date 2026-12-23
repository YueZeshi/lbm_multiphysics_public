"""Strict-configuration tests for the ``demModel`` block.

Role:
    Assert that the parser rejects unknown keys, unknown enum values, missing
    required keys and out-of-region injections with a message that names the
    offending key, and that a legal block round-trips into ``DemConfig``. Pure
    Python: importing ``DEM._config`` never pulls Taichi.
Callers:
    pytest (tests/dem)
"""

import pytest

from DEM._config import DemConfig, initial_particles, parse_dem_model

BASE = {
    "maxParticles": 16,
    "seed": 3,
    "material": {
        "density": 2500.0,
        "restitution": 0.5,
        "friction": 0.3,
        "normalStiffness": 1.0e5,
    },
    "gravity": [0.0, -9.81],
    "timeStep": {"dt": 1.0e-5},
    "domain": {"min": [0.0, 0.0], "max": [0.01, 0.01]},
    "walls": {"bc": "project", "boundary": "auto"},
    "injection": [
        {
            "count": 4,
            "radius": {"min": 5.0e-4, "max": 6.0e-4},
            "region": {"min": [0.0, 0.0], "max": [0.01, 0.01]},
            "velocity": [0.0, 0.0],
            "packing": "lattice",
        }
    ],
    "coupling": {"mode": "off"},
}


def _block(**overrides):
    import copy

    block = copy.deepcopy(BASE)
    for key, value in overrides.items():
        block[key] = value
    return block


def test_legal_block_round_trips():
    cfg = parse_dem_model(_block(), dimension=2)
    assert isinstance(cfg, DemConfig)
    assert cfg.dimension == 2
    assert cfg.tangential_stiffness == pytest.approx(0.4 * 1.0e5)
    assert cfg.coupling_mode == "off"
    assert cfg.dt == pytest.approx(1.0e-5)


def test_unknown_top_key_is_named():
    with pytest.raises(ValueError, match="unknown key"):
        parse_dem_model(_block(particleCount=4), dimension=2)


def test_unknown_material_key_is_named():
    material = dict(BASE["material"])
    material["youngsModulus"] = 1.0e6
    with pytest.raises(ValueError, match="youngsModulus"):
        parse_dem_model(_block(material=material), dimension=2)


def test_unknown_wall_model_is_named():
    with pytest.raises(ValueError, match="walls.bc"):
        parse_dem_model(_block(walls={"bc": "reflect", "boundary": "auto"}), dimension=2)


def test_unknown_coupling_mode_is_named():
    with pytest.raises(ValueError, match="coupling.mode"):
        parse_dem_model(_block(coupling={"mode": "four-way"}), dimension=2)


def test_missing_required_key_is_named():
    block = _block()
    del block["material"]["density"]
    with pytest.raises(ValueError, match="density"):
        parse_dem_model(block, dimension=2)


def test_dimension_mismatch_is_named():
    with pytest.raises(ValueError, match="gravity"):
        parse_dem_model(_block(), dimension=3)


def test_lattice_that_does_not_fit_is_rejected():
    injection = [dict(BASE["injection"][0])]
    injection[0]["count"] = 400
    # maxParticles must be large enough that the fit check is what fails; the
    # check runs when the cloud is built, which is also what --check-config does.
    cfg = parse_dem_model(_block(maxParticles=512, injection=injection), dimension=2)
    with pytest.raises(ValueError, match="does not fit"):
        initial_particles(cfg)


def test_initial_particles_stay_inside_the_domain():
    cfg = parse_dem_model(_block(), dimension=2)
    cloud = initial_particles(cfg)
    assert cloud["pos"].shape == (4, 2)
    lower = cfg.domain_min
    upper = cfg.domain_max
    assert (cloud["pos"] >= lower).all()
    assert (cloud["pos"] <= upper).all()
    gaps = []
    for i in range(4):
        for j in range(i + 1, 4):
            gaps.append(
                ((cloud["pos"][i] - cloud["pos"][j]) ** 2).sum() ** 0.5
                - cloud["radius"][i]
                - cloud["radius"][j]
            )
    assert min(gaps) > 0.0

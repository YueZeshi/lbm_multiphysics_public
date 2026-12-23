"""Long-time zero-gravity lid-driven-cavity DEM–LBM case.

Role:
    Bind the long-time YAML to the unchanged shared lid-cavity gate body, and
    expose fast config-scale checks (2.0 s / 200000 steps / 60 particles, frozen
    working point, and loud rejection of the short-case packing limits).
Callers:
    tests/dem/test_dem_lid_cavity_long.py (pytest, physics gate opt-in)
"""
import copy

from tests.dem import _api, _lid_cavity
from tests.dem._metrics import Check

ROOT = _lid_cavity.ROOT
LONG_CONFIG = ROOT / "configs" / "dem_lid_cavity_2d_long.yaml"
SHORT_CONFIG = _lid_cavity.CONFIG_PATH
STEPS = 200000
SAMPLE_EVERY = 5000
EXPECTED_FRAMES = STEPS // SAMPLE_EVERY + 1


def load_long_case():
    """Load the long YAML through the one legal entry point (R49)."""
    return _lid_cavity.load_case(LONG_CONFIG)


def gate_lid_cavity_long(steps=STEPS, sample_every=SAMPLE_EVERY):
    """Run the shared 25-check gate body against the long case (opt-in)."""
    return _lid_cavity.gate_lid_cavity(
        steps=steps, sample_every=sample_every, config=LONG_CONFIG)


def config_scale_checks():
    """Fast, no-Taichi checks: scaling, frozen physics and negative controls."""
    from DEM._config import initial_particles

    cfg = load_long_case()
    short = _lid_cavity.load_case(SHORT_CONFIG)
    tc, sc = cfg["timeControl"], cfg["spaceControl"]
    model = cfg["demModel"]
    entry = model["injection"][0]
    dt = float(tc["DT"])
    parsed = _api.parse_dem_model(cfg["demModel"], dimension=2)
    cloud = initial_particles(parsed)
    pos = cloud["pos"]
    region = entry["region"]

    old_region = copy.deepcopy(cfg)
    old_region["demModel"]["injection"][0]["region"] = copy.deepcopy(
        short["demModel"]["injection"][0]["region"])
    old_max = copy.deepcopy(cfg)
    old_max["demModel"]["maxParticles"] = short["demModel"]["maxParticles"]

    def raises(block):
        try:
            parsed_block = _api.parse_dem_model(block["demModel"], dimension=2)
            initial_particles(parsed_block)
        except (ValueError, RuntimeError):
            return 1.0
        return 0.0

    checks = [
        Check("end_time_is_2s", float(tc["endTime"]), 2.0, 0.0, "s", "abs"),
        Check("dt_frozen", dt, 1.0e-5, 0.0, "s", "abs"),
        Check("total_steps_200000", float(round(float(tc["endTime"]) / dt)), float(STEPS), 0.0, "1", "abs"),
        Check("frame_cadence_41", float(STEPS) / SAMPLE_EVERY + 1.0, float(EXPECTED_FRAMES), 0.0, "1", "abs"),
        Check("injection_count_60", int(entry["count"]), 60.0, 0.0, "1", "abs"),
        Check("max_particles_ge_60", float(model["maxParticles"]), 60.0, 0.0, "1", "min"),
        Check("seeded_particles_60", float(len(pos)), 60.0, 0.0, "1", "abs"),
        Check("lattice_fits_region_x", float(pos[:, 0].max()), float(region["max"][0]), 0.0, "m", "bound"),
        Check("lattice_fits_region_y", float(pos[:, 1].max()), float(region["max"][1]), 0.0, "m", "bound"),
        Check("gravity_zero_norm", float(sum(abs(x) for x in model["gravity"])), 0.0, 0.0, "m/s2", "bound"),
        Check("injection_velocity_zero", float(sum(abs(x) for x in entry["velocity"])), 0.0, 0.0, "m/s", "bound"),
        Check("seed_frozen", float(model["seed"]), 20261202.0, 0.0, "1", "abs"),
        Check("radius_frozen", float(entry["radius"]["max"]), 1.0e-4, 0.0, "m", "abs"),
        Check("density_frozen", float(model["material"]["density"]), 2.0, 0.0, "kg/m3", "abs"),
        Check("coupling_mode_frozen", 1.0 if parsed.coupling_mode == "one-way" else 0.0, 1.0, 0.0, "1", "abs"),
        Check("viscosity_frozen", float(cfg["flowProperties"]["viscosity"]["value"]), 6.4e-5, 0.0, "m2/s", "abs"),
        Check("lid_speed_frozen", float(cfg["boundaryCondition"]["up"]["flow"]["velocity"][0]), 1.0, 0.0, "m/s", "abs"),
        Check("domain_frozen", float(sc["geometry"][0]), 0.0064, 0.0, "m", "abs"),
        Check("short_case_count_unchanged", float(short["demModel"]["injection"][0]["count"]), 12.0, 0.0, "1", "abs"),
        Check("short_case_end_time_unchanged", float(short["timeControl"]["endTime"]), 0.2, 0.0, "s", "abs"),
        Check("old_region_rejects_60", raises(old_region), 1.0, 0.0, "1", "min"),
        Check("max_particles_32_rejects_60", raises(old_max), 1.0, 0.0, "1", "min"),
    ]
    return checks

"""Gates for the park6 ax mesh-study leg configs (T783, 150 s, eqdepth family).

Role
    The mesh study is only a mesh study if the legs differ ONLY in DX. Two incidents
    are encoded here: a 0.9 mm leg that silently dropped
    ``radiationProperties.bandVolumeWeighting: solid`` (reading it as a mesh point would
    fold a radiation-bookkeeping change into a discretisation slope), and two legs that
    shared one output directory (the no-chemistry A/B overwrote the reference legs
    frames and sampler CSVs).

Callers
    ``make test-fast``; humans adding a mesh leg under
    ``configs/park6_ax_dar1e7_2026-11-02/``.

The family is the ``T783_park6_dar1e7_probe150s_eqdepth*.yaml`` glob. Physics variants
inside it (``_nochem``/``_noflow``/``_norad``) must keep the same geometry and time
stepping as the base leg; ``_dt0p00125`` may change DT and ``_nr30`` may change the radial
extent, because those ARE the knobs they were built to turn. ``_nobw`` may drop
``bandVolumeWeighting`` for the same reason: it is the A/B that measures what dropping it
costs.
"""

from __future__ import annotations

from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
FAMILY = "T783_park6_dar1e7_probe150s_eqdepth*.yaml"
CFG_DIR = REPO / "configs" / "park6_ax_dar1e7_2026-11-02"
BASE = CFG_DIR / "T783_park6_dar1e7_probe150s_eqdepth.yaml"
#: Free to differ from the base leg, because the leg exists to turn that knob.
DT_FREE = "dt0p"
GEOMETRY_FREE = "nr30"
#: The one leg that exists to show what dropping the radiation key does (audit 5.22).
RADIATION_FREE = "nobw"
OUTPUT_KEYS = ("vtk", "ckpt", "snap")
SOLID = "solid"


def load(path):
    """Parsed YAML of one leg config."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def output_paths(cfg):
    """Every path a run of this config writes into (three frame sets plus the samplers)."""
    oc = cfg.get("outputControl") or {}
    paths = [(oc.get(k) or {}).get("path") for k in OUTPUT_KEYS]
    paths.append((cfg.get("sampling") or {}).get("output_dir"))
    return [p for p in paths if p]


def check_leg(name, cfg, base):
    """Problems with one leg, as strings. Empty means it is a clean mesh/physics variant."""
    bad = []
    rad = cfg.get("radiationProperties") or {}
    if RADIATION_FREE not in name and rad.get("bandVolumeWeighting") != SOLID:
        bad.append("%s: radiationProperties.bandVolumeWeighting is %r, not %r -- the 3D twin"
                   " carries %r, so this leg would differ in radiation bookkeeping, not only in DX"
                   % (name, rad.get("bandVolumeWeighting"), SOLID, SOLID))
    if (cfg.get("basic") or {}).get("units") != "si":
        bad.append("%s: basic.units is %r, not %r"
                   % (name, (cfg.get("basic") or {}).get("units"), "si"))
    tc, tc0 = cfg.get("timeControl") or {}, base.get("timeControl") or {}
    sc, sc0 = cfg.get("spaceControl") or {}, base.get("spaceControl") or {}
    if DT_FREE not in name:
        for key in ("DT", "endTime", "startTime"):
            if tc.get(key) != tc0.get(key):
                bad.append("%s: timeControl.%s is %r but the base leg has %r -- a leg named after"
                           " DX must not move the time stepping"
                           % (name, key, tc.get(key), tc0.get(key)))
    if GEOMETRY_FREE not in name and sc.get("geometry") != sc0.get("geometry"):
        bad.append("%s: spaceControl.geometry is %r but the base leg has %r -- changing the radial"
                   " extent changes the cross-section, which audit 5.19 shows moves the centre"
                   " temperature by about 0.65 K per 100 mm^2"
                   % (name, sc.get("geometry"), sc0.get("geometry")))
    return bad


def check_family(paths):
    """Problems across the whole family: physics keys, then output-path collisions."""
    paths = [Path(p) for p in paths]
    if not paths:
        return ["NO TEETH: no config matched %s under %s" % (FAMILY, CFG_DIR)]
    base = load(BASE)
    bad = []
    owner = {}
    for path in paths:
        cfg = load(path)
        bad.extend(check_leg(path.name, cfg, base))
        for out in output_paths(cfg):
            if out in owner and owner[out] != path.name:
                bad.append("%s and %s both write %r -- one run silently overwrites the others"
                           " frames and sampler CSVs" % (owner[out], path.name, out))
            owner[out] = path.name
    return bad


def family_paths():
    return sorted(CFG_DIR.glob(FAMILY))


def test_every_mesh_leg_carries_the_same_physics_as_the_base_leg():
    paths = family_paths()
    assert len(paths) >= 5, "NO TEETH: only %d configs matched %s" % (len(paths), FAMILY)
    assert check_family(paths) == []


def test_the_checker_rejects_a_leg_that_dropped_the_radiation_key():
    base = load(BASE)
    cfg = yaml.safe_load(yaml.safe_dump(base))
    cfg["radiationProperties"].pop("bandVolumeWeighting", None)
    bad = check_leg("T783_park6_dar1e7_probe150s_eqdepth_dx0p99.yaml", cfg, base)
    assert any("bandVolumeWeighting" in b for b in bad), bad


def test_the_checker_rejects_two_legs_writing_the_same_directory(tmp_path):
    base = load(BASE)
    a = tmp_path / "a.yaml"
    b = tmp_path / "b.yaml"
    a.write_text(yaml.safe_dump(base), encoding="utf-8")
    b.write_text(yaml.safe_dump(base), encoding="utf-8")
    bad = check_family([a, b])
    assert any("both write" in x for x in bad), bad


def test_the_checker_rejects_a_leg_that_moved_the_time_stepping():
    base = load(BASE)
    cfg = yaml.safe_load(yaml.safe_dump(base))
    cfg["timeControl"]["DT"] = 0.005
    bad = check_leg("T783_park6_dar1e7_probe150s_eqdepth_dx0p99.yaml", cfg, base)
    assert any("timeControl.DT" in x for x in bad), bad
    assert not [x for x in check_leg("T783_park6_dar1e7_probe150s_eqdepth_dt0p00125.yaml", cfg, base)
                if "timeControl.DT" in x]

"""Role:
    Verify reproducible packed-bed geometry, exact restart handoff and segment output.
Callers:
    Packed-bed runner regression tests.
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "scripts" / "experiments"
CASE = ROOT / "configs" / "packed_disks_2d_40x10mm_bed3mm_200um_u1mms_20261204.json"
PACK = ROOT / "configs" / "packed_disks_2d_40x10mm_bed3mm_200um_u1mms_20261204_packing.json"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_case_and_packing_manifest_are_self_contained_and_exact():
    case = json.loads(CASE.read_text(encoding="utf-8"))
    pack = json.loads(PACK.read_text(encoding="utf-8"))
    assert case["domain"] == {"width_m": .010, "height_m": .040, "dx_m": 5e-5, "dt_s": 5e-5}
    assert case["bed"]["particle_count"] == pack["packing"]["count"] == 1070
    assert case["bed"]["centers_m"] == pack["centers_m"]
    assert case["bed"]["packing_seed"] == pack["seed"] == 20261206
    assert len({tuple(center) for center in pack["centers_m"]}) == 1070
    assert case["bed"]["packing_bounds_m"] == pack["packing"]["x_bounds_m"]


def test_analytic_cutcell_and_rsa_exact_pack_reuse():
    cutcell = _load("packed_cutcell_test", EXP / "packed_disk_cutcell.py")
    rsa = _load("packed_rsa_test", EXP / "random_disk_rsa.py")
    pack = json.loads(PACK.read_text(encoding="utf-8"))
    centers = [tuple(pair) for pair in pack["centers_m"]]
    occ = cutcell.circle_union_volume_fraction(200, 800, 5e-5, 1e-4, centers)
    assert occ.shape == (200, 800)
    assert np.isfinite(occ).all() and occ.min() >= 0 and occ.max() <= 1
    assert float(occ.sum()) == pytest.approx(13446.0166, rel=1e-7)
    assert pack["packing"]["realized_projected_fraction"] == pytest.approx(.3001342981554534)
    assert rsa.random_sequential_adsorption.__name__ == "random_sequential_adsorption"


def test_runner_accepts_exact_reproduction_manifest_packing_argument():
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    assert 'p.add_argument("--packing-json", type=Path' in source
    assert 'packing_data=json.loads(a.packing_json.read_text(encoding="utf-8"))' in source
    assert "circle_union_volume_fraction(nx,ny,a.dx,a.diameter/2,centers)" in source


def test_saved_packing_can_be_loaded_by_the_rsa_reproducer(tmp_path, monkeypatch):
    import sys

    monkeypatch.chdir(ROOT)
    manifest = json.loads(PACK.read_text(encoding="utf-8"))
    out = tmp_path / "packing-copy.json"
    monkeypatch.setattr(sys, "argv", ["random_disk_rsa.py", "--out", str(out),
        "--width", "0.01", "--height", "0.04", "--diameter", "0.0002",
        "--packing-json", str(PACK)])
    _load("random_disk_rsa_cli_test", EXP / "random_disk_rsa.py").main()
    result=json.loads(out.read_text(encoding="utf-8"))
    assert result["centers_m"]==manifest["centers_m"]
    assert len(result["centers_m"])==1070
    assert result["packing"]["seed"]==20261206


def test_resume_checkpoint_import_occurs_after_solver_initialization():
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    init_at = source.index("solver.init_simulation()")
    import_at = source.index("solver.import_checkpoint(str(source_checkpoint)")
    assert init_at < import_at
    assert 'if not x.stem.endswith("_particles")' in source
    assert "checkpoint filename/embedded step mismatch" in source
    assert 'source history does not terminate at the selected checkpoint' in source


def test_fresh_run_initializes_history_and_saves_exact_packing_metadata():
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    assert "hist=[]" in source
    assert 'packing_data=json.loads(a.packing_json.read_text(encoding="utf-8"))' in source
    assert '"packing":packing_meta' in source
    assert "packing center {i} is outside saved packing/domain bounds" in source
    assert 'step==target and step%interval_steps==0' in source
    assert 'create_packed_bed_fields_gif.py' in source


def test_resume_filters_particle_inventory_and_protects_source_checkpoint():
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    assert 'if not x.stem.endswith("_particles")' in source
    assert "in_place_resume" not in source
    assert 'resume output is not empty' in source
    assert 'max_segment_steps=max(1,round(a.max_segment_seconds/a.dt))' in source


def test_resume_restores_geometry_diameter_instead_of_cli_default():
    """A 500 um checkpoint must resume at its own diameter, not the 200 um default.

    The guarded continuation does not forward --diameter; before the fix the
    resumed solver rebuilt the occupancy mask at the default 200 um and failed
    the coefDarcy geometry check (max_abs=0.25 > 1e-6).
    """
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    restore_at = source.index('a.diameter=resume_geometry["diameter_m"]')
    occupancy_at = source.index(
        "occupancy = (circle_union_volume_fraction(nx,ny,a.dx,a.diameter/2,centers)")
    assert restore_at < occupancy_at


def test_completion_requires_wood_and_intermediate_exhaustion():
    """Wood-only completion is not the physical end state: intermediate must also decay."""
    runner = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    guard = (EXP / "continue_packed_bed_guarded.py").read_text(encoding="utf-8")
    driver = (EXP / "auto_run_ramp_packed_bed.py").read_text(encoding="utf-8")
    # Runner exposes the knob, persists it, and gates the loop/summary on BOTH.
    assert 'p.add_argument("--intermediate-exhausted-fraction"' in runner
    assert '"intermediate_exhausted_fraction":a.intermediate_exhausted_fraction' in runner
    assert "genuine_completion = completion>=1.0 and intermediate_fraction<=a.intermediate_exhausted_fraction" in runner
    assert "if genuine_completion or stop_requested:break" in runner
    assert '"genuine_completion":bool(genuine_completion)' in runner
    assert '"intermediate_sum":intermediate_sum' in runner
    assert 'if hist and hist[-1].get("genuine_completion",False)' in runner
    # Peak survives restart from stored history / field snapshots, not truncated history.
    assert "stored_peaks=[r.get(\"intermediate_sum\") for r in hist" in runner
    assert 'peak_intermediate=v if peak_intermediate is None else max(peak_intermediate,v)' in runner
    # Guard + driver must not accept wood-only completion as terminal.
    assert 'hist[-1].get("genuine_completion",False)' in guard
    assert 'row.get("genuine_completion", False)' in driver
    assert 'row.get("particle_completion_fraction", 0.0) >= 1.0' not in driver


def test_guard_checkpoint_period_is_segment_end_only():
    source = (EXP / "continue_packed_bed_guarded.py").read_text(encoding="utf-8")
    assert 'checkpoint_every = "1000000000"' in source
    assert '"--checkpoint-every",checkpoint_every' in source
    assert '"--checkpoint-every","10000"' not in source
BUFFER_CASE = ROOT / "configs" / "packed_disks_2d_40x20mm_bed3mm_200um_u1mms_20261204_buffer5mm.json"
BUFFER_PACK = ROOT / "configs" / "packed_disks_2d_40x20mm_bed3mm_200um_u1mms_20261204_buffer5mm_packing.json"
SHIFT_M = 0.005


def test_extended_buffer_manifest_shifts_only_geometry():
    base_pack = json.loads(PACK.read_text(encoding="utf-8"))
    pack = json.loads(BUFFER_PACK.read_text(encoding="utf-8"))
    base_case = json.loads(CASE.read_text(encoding="utf-8"))
    case = json.loads(BUFFER_CASE.read_text(encoding="utf-8"))
    assert pack["domain_width_m"] == case["domain"]["width_m"] == 0.02
    assert pack["domain_height_m"] == case["domain"]["height_m"] == 0.04
    assert pack["bed_x_m"] == pytest.approx([0.0085, 0.0115])
    assert case["bed"]["x_min_m"] == pytest.approx(0.0085)
    assert case["bed"]["x_max_m"] == pytest.approx(0.0115)
    assert pack["packing"]["x_bounds_m"] == case["bed"]["packing_bounds_m"] == pytest.approx([0.0086, 0.0114])
    assert pack["centers_m"] == [[x + SHIFT_M, y] for x, y in base_pack["centers_m"]]
    assert case["bed"]["centers_m"] == pack["centers_m"]
    assert len(pack["centers_m"]) == 1070
    for section in ("flow", "thermal", "chemistry"):
        assert case[section] == base_case[section]
    assert case["bed"]["particle_count"] == base_case["bed"]["particle_count"] == 1070
    assert case["bed"]["particle_diameter_m"] == base_case["bed"]["particle_diameter_m"]
    assert case["bed"]["buffer_extension_m_per_side"] == SHIFT_M


def test_extended_buffer_occupancy_preserves_particle_cells():
    cutcell = _load("packed_cutcell_buffer_test", EXP / "packed_disk_cutcell.py")
    pack = json.loads(BUFFER_PACK.read_text(encoding="utf-8"))
    centers = [tuple(pair) for pair in pack["centers_m"]]
    occ = cutcell.circle_union_volume_fraction(400, 800, 5e-5, 1e-4, centers)
    assert occ.shape == (400, 800)
    assert np.isfinite(occ).all() and occ.min() >= 0 and occ.max() <= 1
    assert float(occ.sum()) == pytest.approx(13446.0166, rel=1e-7)


def test_guarded_controller_uses_case_grid_for_preflight():
    source = (EXP / "continue_packed_bed_guarded.py").read_text(encoding="utf-8")
    assert '"--nx",str(nx)' in source
    assert '"--ny",str(ny)' in source
    assert '"--nx","200"' not in source
    assert 'wait_for_preflight(pre_nx,pre_ny' in source


def test_runner_has_zero_inlet_corner_velocity_option():
    source = (EXP / "run_2d_packed_disk_bed.py").read_text(encoding="utf-8")
    assert 'p.add_argument("--zero-inlet-corner-velocity", action="store_true"' in source
    assert "solver.set_v_bc_profile(0,vprofile)" in source
    assert "vprofile[:,1:-1,0,0]=effective_inlet*a.dt/a.dx" in source
    assert '"zero_inlet_corner_velocity":bool(a.zero_inlet_corner_velocity)' in source
    assert 'resume_config.get("zero_inlet_corner_velocity",False)' in source
    assert 'p.add_argument("--inlet-wall-corners-solid", action="store_true"' in source
    assert "solver.add_solid(corner_solid)" in source
    assert '"inlet_wall_corners_solid":bool(a.inlet_wall_corners_solid)' in source


def test_guard_waits_for_idle_gpu_without_pid_classification():
    source = (EXP / "continue_packed_bed_guarded.py").read_text(encoding="utf-8")
    assert "def wait_for_preflight(" in source
    assert "wait_for_preflight(pre_nx,pre_ny,a.poll_seconds)" in source
    assert "other_first_seen" not in source
    assert "persistent_others" not in source
    assert "another compute process persisted during segment" not in source
    assert "Windows/WDDM reports several shim PIDs" in source
    assert "now=time.monotonic()" in source
    assert "now-wall_start>=a.stop_after_seconds" in source
    assert "except ValueError:used_memory=0.0" in source
    assert "cannot consume the GPU" in source


def test_nebb_flow_face_skips_solid_corner_cells():
    source = (ROOT / "src" / "LBM" / "LBM2D" / "_boundary.py").read_text(encoding="utf-8")
    start = source.index("def _nebb_face(")
    end = source.index("def _nebb_aa_face(", start)
    body = source[start:end]
    assert "if self.solid[i, j, k] < 1.0:" in body
    assert "bchandler.apply_NEBB_flow_face(" in body
    assert "self._apply_scalar_bc(face, i, j, k)" in body
    assert body.index("if self.solid[i, j, k] < 1.0:") < body.index("bchandler.apply_NEBB_flow_face(")

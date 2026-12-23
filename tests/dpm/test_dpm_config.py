"""dpmModel config-section tests (R5 promotion, criterion 2/3)."""

import os
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("src")

import pytest  # noqa: E402
import ruamel.yaml as ry  # noqa: E402


def _base_config():
    return {
        "basic": {"name": "dpm_cfg_test", "dimension": 2},
        "dpmModel": {
            "maxParticles": 64,
            "coupling": "two-way",
            "gravity": [0.0, -9.81],
            "wallBC": "reflect",
            "injection": [{
                "region": {"x": [0.4, 0.6], "y": [0.4, 0.6]},
                "count": 5,
                "diameter": 1e-5,
                "density": 2500,
                "velocity": [0.0, 0.0],
            }],
        },
    }


def _make_solver(name):
    import taichi as ti

    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)
    lb = LBM2DSolver(
        20.0, 40.0, 1.0, 1.0, 1.0, name=name,
        isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )
    lb._allocate_fields()
    lb.init_python()
    return lb


def test_load_dpm_model_attaches():
    from LBM.config._dpm_loader import load_dpm_model

    lb = _make_solver("dpm_cfg_ok")
    dpm = load_dpm_model(_base_config(), lb, __import__("logging").getLogger("t"))
    assert dpm is not None
    assert lb.dpm is dpm
    assert lb._has_dpm is True
    assert int(dpm.n_active[None]) == 5
    assert int(dpm.coupling_mode[None]) == 1  # two-way


def test_load_dpm_model_rejects_bad_coupling():
    from LBM.config._dpm_loader import load_dpm_model

    lb = _make_solver("dpm_cfg_bad")
    cfg = _base_config()
    cfg["dpmModel"]["coupling"] = "magic"
    with pytest.raises(ValueError, match="coupling"):
        load_dpm_model(cfg, lb, __import__("logging").getLogger("t"))


def test_template_config_parses():
    yp = ry.YAML(typ="safe")
    with open(REPO / "configs" / "dpm_settling_2d.yaml", encoding="utf-8") as f:
        cfg = yp.load(f)
    assert cfg["dpmModel"]["coupling"] == "one-way"
    assert cfg["dpmModel"]["injection"][0]["count"] >= 1

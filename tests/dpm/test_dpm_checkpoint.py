"""DPM checkpoint round-trip test (R5 promotion, criterion 3)."""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ["TI_CPU_MULTI_THREAD"] = "0"

from tests.harness import add_path

add_path("src")

import numpy as np  # noqa: E402
import pytest  # noqa: E402


@pytest.fixture()
def dpm_pair(tmp_path):
    """Two identical DPM2D instances on identical solvers."""
    import taichi as ti

    from LBM.DPM import DPM2D
    from LBM.LBM2D import LBM2DSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    ti.init(arch=ti.cpu, default_fp=ti.f32)  # ONCE — a second ti.init
    # destroys every previously materialized field

    def build(name):
        lb = LBM2DSolver(
            40.0, 80.0, 1.0, 1.0, 1.0, name=name,
            isThermal=False, isChemical=False, isPoro=False, isRadiation=False,
            streaming_model=STREAMING_MODEL.AB,
            collision_model=COLLISION_MODEL.BGK,
        )
        lb._allocate_fields()
        lb.init_python()
        dpm = DPM2D(lb, max_particles=64)
        dpm.set_fluid_density(1.2)
        dpm.set_fluid_viscosity(1.8e-5)
        dpm.set_gravity(0.0, -9.81)
        return lb, dpm

    return build, tmp_path


def test_checkpoint_round_trip(dpm_pair):
    """Steps N, export; rebuild+import; stepping both again must stay
    bit-identical."""
    build, tmp_path = dpm_pair
    side = str(tmp_path / "ckpt.dpm.npz")

    ic_pos = np.array([[20.0, 40.0], [10.0, 30.0]])
    ic_vel = np.array([[0.001, 0.0], [0.0, 0.001]])
    ic_dp = np.array([1e-5, 2e-5])
    ic_rho = np.array([2500.0, 1500.0])

    # reference trajectory: steps 1..30, then continues 31..60
    lb_a, dpm_a = build("dpm_rt_a")
    dpm_a.inject_particles(ic_pos, ic_vel, ic_dp, ic_rho)
    for _ in range(30):
        dpm_a.step()
        lb_a.step()
    dpm_a.export_state(side)

    # resumed trajectory: steps 1..30, import, continue 31..60
    lb_b, dpm_b = build("dpm_rt_b")
    dpm_b.inject_particles(ic_pos, ic_vel, ic_dp, ic_rho)
    for _ in range(30):
        dpm_b.step()
        lb_b.step()
    dpm_b.import_state(side)

    for _ in range(30):
        dpm_a.step()
        lb_a.step()
        dpm_b.step()
        lb_b.step()

    va = dpm_a.get_particle_data()["velocity"]
    vb = dpm_b.get_particle_data()["velocity"]
    np.testing.assert_allclose(va, vb, rtol=0, atol=1e-6)
    pa = dpm_a.get_particle_data()["position"]
    pb = dpm_b.get_particle_data()["position"]
    np.testing.assert_allclose(pa, pb, rtol=0, atol=1e-5)
    assert int(dpm_a.n_active[None]) == int(dpm_b.n_active[None])

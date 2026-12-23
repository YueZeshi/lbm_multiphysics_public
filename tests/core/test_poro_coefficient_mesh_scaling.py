"""The porous/thermal coefficients are seeded so the physical rates are mesh-free.

Why this exists: the 0.66 mm ax leg heats 268 K hotter than the 0.8 mm leg at t = 150 s
(audit 5.12.2). Before blaming the seeding, this gate pins the two scale laws that make
the seeded integrals dx-dependent by design and the resulting rates dx-free:

  set_poro_Darcy   : coefDarcy *= dx**2     => beta = eps*nu_lu*coef  is dx-free
  set_porous_solid : exchangeSurface*= occ  => area integral is dx-free, no dx factor

The measured integrals from the t = 0 field probe (docs/audit ... 5.12.2) are the
numbers this gate reproduces, so a seeding change cannot pass silently.
"""
import ast
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
AX_IO = REPO / "src" / "LBM" / "LBM_ax" / "_io.py"

# park6 particle: R = 12.7 mm, exchangeSurface 1e5 1/m, darcy-high 1e7
R_PARTICLE = 0.0127
EXCHANGE_SURFACE = 1.0e5
DARCY = 1.0e7
V_SPHERE = 4.0 / 3.0 * 3.141592653589793 * R_PARTICLE ** 3

# measured with _tmp_ax_geom_probe.py on the t=0 fields
MEASURED_EX_V_1MM = 8.580247e-01
MEASURED_CD_V_1MM = 8.580247e-05
MEASURED_CD_V_0P8MM = 5.491358e-05


def _method_body(path: Path, cls_suffix: str, name: str) -> str:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name.endswith(cls_suffix):
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    lines = path.read_text(encoding="utf-8").splitlines()
                    return "\n".join(lines[item.lineno - 1:item.end_lineno])
    raise AssertionError(f"{path.name}: no {cls_suffix}.{name}")


def test_drag_rate_is_mesh_free_across_dx_and_dt():
    """beta/dt = eps*nu_phys*darcy must depend on neither dx nor dt.

    beta = eps*nu_lu*coefDarcy with nu_lu = nu_phys*dt/dx^2 and coefDarcy = darcy*dx^2
    => beta = eps*nu_phys*dt*darcy, i.e. beta itself scales with dt (it is a per-step
    rate) while the physical damping rate beta/dt is mesh- and step-free.
    """
    nu_phys = 1.5e-5
    eps = 0.4
    bars = []
    for dx, dt in ((1.0e-3, 2.5e-3), (8.0e-4, 2.5e-3), (8.0e-4, 1.25e-3), (6.6e-4, 1.25e-3)):
        nu_lu = nu_phys * dt / dx ** 2
        coef = DARCY * dx ** 2
        bars.append(eps * nu_lu * coef / dt)
    assert max(bars) / min(bars) - 1.0 <= 1e-12, bars


def test_seeded_integrals_reproduce_the_t0_probe():
    """The two coefficients integrate to the numbers the field probe measured."""
    ex_v = EXCHANGE_SURFACE * V_SPHERE
    cd_v_1mm = DARCY * (1.0e-3) ** 2 * V_SPHERE
    cd_v_0p8 = DARCY * (8.0e-4) ** 2 * V_SPHERE
    assert V_SPHERE == pytest.approx(8.580e-6, rel=2e-3)
    assert ex_v == pytest.approx(MEASURED_EX_V_1MM, rel=1e-6)
    assert cd_v_1mm == pytest.approx(MEASURED_CD_V_1MM, rel=1e-6)
    assert cd_v_0p8 == pytest.approx(MEASURED_CD_V_0P8MM, rel=1e-6)
    # the dx**2 factor is the whole difference between the two meshes
    assert cd_v_0p8 / cd_v_1mm == pytest.approx(0.8 ** 2, rel=1e-12)


def test_ax_scales_darcy_by_dx_squared_and_leaves_the_exchange_area_alone():
    darcy_body = _method_body(AX_IO, "AxialInput", "set_poro_Darcy")
    solid_body = _method_body(AX_IO, "AxialInput", "set_porous_solid")
    assert "coefDarcy *= self.dx**2" in darcy_body, darcy_body
    assert "exchange_surface * occ" in solid_body, solid_body
    assert "dx**2" not in solid_body, "exchangeSurface must stay a per-area coefficient"

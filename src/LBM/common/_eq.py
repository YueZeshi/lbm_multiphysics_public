"""Shared equilibrium distribution functions for LBM (all @ti.func, inlined at compile
time).  Parameters are explicit so D2Q9/D3Q19/D2Q5/D3Q7 share one implementation.
"""

import taichi as ti

from ..util.flag import FLUID_STATE_EQUATION

# Generic equilibrium (cs² = 1/3, cs²_inv = 3.0): D2Q9/D3Q19 flow, D2Q5 scalar.


@ti.func
def equilibrium_cs3(
    s: ti.i32, rho: ti.f32, u: ti.template(), w: ti.template(), e: ti.template()
) -> ti.f32:
    """Equilibrium for cs² = 1/3 (D2Q9, D3Q19, D2Q5): ``w[s]*rho*(1 + 3·eu + 4.5·eu² - 1.5·uv)``."""
    eu = e[s].dot(u)
    uu = u.dot(u)
    return w[s] * rho * (1.0 + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)


@ti.func
def equilibrium_cs3_ic(
    s: ti.i32, rho: ti.f32, u: ti.template(), w: ti.template(), e: ti.template()
) -> ti.f32:
    """Incompressible equilibrium for cs² = 1/3: ``w[s]*(rho + 3·eu + 4.5·eu² - 1.5·uv)``
    — no rho factor on the bracket, rho sits inside the linear term."""
    eu = e[s].dot(u)
    uu = u.dot(u)
    return w[s] * (rho + 3.0 * eu + 4.5 * eu * eu - 1.5 * uu)


@ti.func
def equilibrium_cs3_eos(
    s: ti.i32, rho: ti.f32, u: ti.template(), w: ti.template(), e: ti.template(), EOS: ti.template()
) -> ti.f32:
    """Equilibrium with EOS selection (cs² = 1/3): delegates to ``equilibrium_cs3``
    (COMPRESSIBLE) or ``equilibrium_cs3_ic`` (INCOMPRESSIBLE)."""
    if ti.static(EOS == FLUID_STATE_EQUATION.INCOMPRESSIBLE):
        return equilibrium_cs3_ic(s, rho, u, w, e)
    return equilibrium_cs3(s, rho, u, w, e)


# Generic equilibrium (cs² = 1/4, cs²_inv = 4.0): D3Q7 scalar.


@ti.func
def equilibrium_cs4(
    s: ti.i32, S: ti.f32, u: ti.template(), w: ti.template(), e: ti.template()
) -> ti.f32:
    """Equilibrium for cs² = 1/4 (D3Q7 scalar): ``w[s]*S*(1 + 4·eu + 8·eu² - 2·uv)``."""
    eu = e[s].dot(u)
    uu = u.dot(u)
    return w[s] * S * (1.0 + 4.0 * eu + 8.0 * eu * eu - 2.0 * uu)

"""Analytic 2-D S-shaped pipe wall: strict parser and Taichi projection helper.

Role:
    Own the strict ``demModel.walls.geometry`` parser, the scalar signed-distance
    oracle and the Taichi func ``pipe_project`` that ``DEMSystem._advance_kernel``
    calls instead of the box clamp when a pipe is selected. No LBM solver is
    imported here, so the decoupled DEM package stays standalone.
Callers:
    DEM._config, DEM._core
"""
import math

import numpy as np
import taichi as ti

GEOMETRY_BOX = 0
GEOMETRY_PIPE = 1
PIPE_TYPE = "pipe"
MAX_AMPLITUDE_RATIO = 0.2
PARAM_COUNT = 7
_MISSING = object()

WALL_GEOMETRY_KEYS = ("type", "pipe")
PIPE_KEYS = ("length", "amplitude", "halfWidth", "xRange", "closedEnds", "friction")
PIPE_TYPES = (PIPE_TYPE,)


# -------------------------------------------------------------- strict parsing
def _map(value, where):
    if not isinstance(value, dict):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}")
    return value


def _unknown(mapping, allowed, where):
    unknown = sorted(set(mapping) - set(allowed))
    if unknown:
        raise ValueError(
            f"{where} has unknown key(s) {unknown}; supported keys: {sorted(allowed)}"
        )


def _need(mapping, key, where, default=_MISSING):
    if key in mapping:
        return mapping[key]
    if default is _MISSING:
        raise ValueError(f"{where} is missing the required key {key!r}")
    return default


def _number(mapping, key, where, default=_MISSING):
    value = _need(mapping, key, where, default)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} must be a number, got {value!r}")
    return float(value)


def _enum(mapping, key, where, choices, default=_MISSING):
    value = _need(mapping, key, where, default)
    if not isinstance(value, str) or value.strip().lower() not in choices:
        raise ValueError(f"{where}.{key} must be one of {list(choices)}, got {value!r}")
    return value.strip().lower()


def _flag(mapping, key, where, default=False):
    value = _need(mapping, key, where, default)
    if not isinstance(value, bool):
        raise ValueError(f"{where}.{key} must be a boolean, got {value!r}")
    return value


def parse_wall_geometry(walls, *, dimension, domain_min, domain_max,
                        wall_bc, coupling_mode):
    """Return the validated pipe spec, or ``None`` when no geometry is declared.

    Every unknown key, unknown enum, unsupported dimension/combination and
    impossible geometry fails loudly (R16); the legal defaults are written here
    explicitly rather than guessed by the caller.
    """
    if "geometry" not in walls:
        return None
    where = "demModel.walls.geometry"
    geometry = _map(walls["geometry"], where)
    _unknown(geometry, WALL_GEOMETRY_KEYS, where)
    kind = _enum(geometry, "type", where, PIPE_TYPES)
    if int(dimension) != 2:
        raise ValueError(
            f"{where}: pipe wall is 2D-only; got basic.dimension={dimension}"
        )
    if wall_bc != "project":
        raise ValueError(
            f"{where} requires demModel.walls.bc='project', got {wall_bc!r}"
        )
    if coupling_mode != "off":
        raise ValueError(
            f"{where} requires demModel.coupling.mode='off', got {coupling_mode!r}"
        )
    p_where = f"{where}.pipe"
    pipe = _map(_need(geometry, "pipe", where), p_where)
    _unknown(pipe, PIPE_KEYS, p_where)

    length = _number(pipe, "length", p_where)
    if length <= 0.0:
        raise ValueError(f"{p_where}.length must be positive, got {length!r}")
    amplitude = _number(pipe, "amplitude", p_where)
    if amplitude < 0.0:
        raise ValueError(f"{p_where}.amplitude must be non-negative, got {amplitude!r}")
    half_width = _number(pipe, "halfWidth", p_where)
    if half_width <= 0.0:
        raise ValueError(f"{p_where}.halfWidth must be positive, got {half_width!r}")

    raw_range = _need(pipe, "xRange", p_where, default=None)
    if raw_range is None:
        x0, x1 = float(domain_min[0]), float(domain_max[0])
    else:
        if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
            raise ValueError(
                f"{p_where}.xRange must be [x0, x1], got {raw_range!r}"
            )
        x0 = _number({"x0": raw_range[0]}, "x0", p_where)
        x1 = _number({"x1": raw_range[1]}, "x1", p_where)
    if x1 <= x0:
        raise ValueError(f"{p_where}.xRange needs x1 > x0, got [{x0}, {x1}]")
    closed = _flag(pipe, "closedEnds", p_where, default=True)
    friction = _flag(pipe, "friction", p_where, default=False)

    if amplitude / length > MAX_AMPLITUDE_RATIO:
        raise ValueError(
            f"{p_where}: amplitude/length = {amplitude / length:.4g} exceeds the "
            f"{MAX_AMPLITUDE_RATIO:g} curvature limit; the nearest-point "
            f"projection can become ambiguous"
        )
    # The offset wall self-intersects when W exceeds the centreline's minimum
    # radius of curvature R_min = 1/(A*k^2); then the signed distance is not a
    # function of x and the Newton projection has no unique solution.
    if amplitude > 0.0:
        k = 2.0 * math.pi / length
        r_min = 1.0 / (amplitude * k * k)
        if half_width >= r_min:
            raise ValueError(
                f"{p_where}: halfWidth {half_width:.4g} m must be smaller than the "
                f"centreline's minimum curvature radius {r_min:.4g} m; otherwise "
                f"the wall offset self-intersects and the projection is ambiguous"
            )
    y_span = float(domain_max[1]) - float(domain_min[1])
    if y_span < 2.0 * (amplitude + half_width):
        raise ValueError(
            f"{where}: domain y span {y_span:.4g} m must be at least "
            f"2*(amplitude+halfWidth) = {2.0 * (amplitude + half_width):.4g} m"
        )
    return {
        "code": GEOMETRY_PIPE,
        "type": kind,
        "amplitude": amplitude,
        "wavenumber": 2.0 * math.pi / length,
        "x0": x0,
        "x1": x1,
        "half_width": half_width,
        "closed_ends": closed,
        "friction": friction,
    }


def geometry_fields(spec, ndim):
    """Turn a validated spec into seven Ti scalars, or ``None`` for box mode."""
    if spec is None:
        return None
    if int(ndim) != 2:
        raise ValueError(f"pipe wall is 2D-only; got ndim={ndim}")
    if not isinstance(spec, dict) or spec.get("type") != PIPE_TYPE:
        raise ValueError(f"unsupported wall geometry {spec!r}; expected {PIPE_TYPE!r}")
    return [
        float(spec["amplitude"]),
        float(spec["wavenumber"]),
        float(spec["x0"]),
        float(spec["x1"]),
        float(spec["half_width"]),
        1.0 if spec["closed_ends"] else 0.0,
        1.0 if spec["friction"] else 0.0,
    ]


def prepare_geometry(spec, ndim, wall_mode):
    """Validate a setter request and return ``(code, fields)`` for the system."""
    values = geometry_fields(spec, ndim)
    if values is None:
        return GEOMETRY_BOX, None
    if int(wall_mode) != 1:
        raise ValueError(
            "pipe wall requires set_wall_bc('project'); got wall_mode="
            f"{int(wall_mode)}"
        )
    return GEOMETRY_PIPE, values


def signed_distance(x, y, spec):
    """Numpy signed distance from the pipe centreline (positive = upper side).

    Two Newton steps locate the nearest centreline point; the tangent-line
    formula is the fallback when the derivative denominator is degenerate.
    """
    xx = np.asarray(x, dtype=np.float64)
    yy = np.asarray(y, dtype=np.float64)
    a = float(spec["amplitude"])
    k = float(spec["wavenumber"])
    x0 = float(spec["x0"])
    x1 = float(spec["x1"])
    xr = np.clip(xx, x0, x1)
    for _ in range(2):
        yc = a * np.sin(k * (xr - x0))
        dyc = a * k * np.cos(k * (xr - x0))
        d2yc = -k * k * yc
        f = (xr - xx) + (yc - yy) * dyc
        fp = 1.0 + dyc * dyc + (yc - yy) * d2yc
        safe = np.where(np.abs(fp) > 1e-12, fp, np.sign(fp) * 1e-12)
        xr = np.clip(xr - f / safe, x0, x1)
    yc = a * np.sin(k * (xr - x0))
    dyc = a * k * np.cos(k * (xr - x0))
    inv = 1.0 / np.sqrt(1.0 + dyc * dyc)
    return (xx - xr) * (-dyc * inv) + (yy - yc) * inv


def validate_geometry_seeds(spec, pos, radius):
    """Reject a seed cloud that starts outside the pipe or exceeds its half-width."""
    if spec is None:
        return
    radii = np.asarray(radius, dtype=np.float64).reshape(-1)
    if radii.size and float(np.max(radii)) >= float(spec["half_width"]):
        raise ValueError(
            f"demModel.walls.geometry.pipe.halfWidth must exceed the largest "
            f"particle radius {float(np.max(radii)):.4g} m"
        )
    positions = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    if not positions.size:
        return
    residual = np.abs(signed_distance(positions[:, 0], positions[:, 1], spec)) \
        + radii - float(spec["half_width"])
    if np.any(residual > 0.0):
        worst = float(np.max(residual))
        raise ValueError(
            f"demModel.injection: {int(np.count_nonzero(residual > 0.0))} seed(s) "
            f"start outside the pipe (max penetration {worst:.4g} m); seed the "
            f"inlet inside |signed distance| <= halfWidth - radius"
        )


# --------------------------------------------------------------- Taichi device
@ti.func
def pipe_project(px, py, vx, vy, radius, restitution, friction_mu, params):
    """Project one 2-D disk into the pipe and reflect its normal velocity.

    ``params`` is [A, k, x0, x1, W, closedEnds, frictionOn].  Returns the
    corrected ``(px, py, vx, vy)``; the call is inlined into the one step kernel.
    """
    a = params[0]
    k = params[1]
    x0 = params[2]
    x1 = params[3]
    width = params[4]
    closed = params[5] > 0.5
    friction_on = params[6] > 0.5
    xr = ti.min(ti.max(px, x0), x1)
    for _ in range(2):
        yc = a * ti.sin(k * (xr - x0))
        dyc = a * k * ti.cos(k * (xr - x0))
        d2yc = -k * k * yc
        f = (xr - px) + (yc - py) * dyc
        fp = 1.0 + dyc * dyc + (yc - py) * d2yc
        denom = ti.max(ti.abs(fp), 1e-12)
        step = f / denom
        if fp < 0.0:
            step = -step
        xr = ti.min(ti.max(xr - step, x0), x1)
    yc = a * ti.sin(k * (xr - x0))
    dyc = a * k * ti.cos(k * (xr - x0))
    inv = 1.0 / ti.sqrt(1.0 + dyc * dyc)
    nx = -dyc * inv
    ny = inv
    s = (px - xr) * nx + (py - yc) * ny
    limit = width - radius
    sign = 1.0
    if s <= 0.0:
        sign = -1.0
    if ti.abs(s) > limit:
        px = xr + sign * limit * nx
        py = yc + sign * limit * ny
        vn = vx * nx + vy * ny
        if sign * vn > 0.0:
            impulse = (1.0 + restitution) * vn
            vx -= impulse * nx
            vy -= impulse * ny
            if friction_on:
                tx = ny
                ty = -nx
                vt = vx * tx + vy * ty
                cap = friction_mu * (1.0 + restitution) * ti.abs(vn)
                dv = ti.min(ti.abs(vt), cap)
                if vt > 0.0:
                    dv = -dv
                vx += dv * tx
                vy += dv * ty
    if closed:
        low = x0 + radius
        high = x1 - radius
        if px < low:
            px = low
            if vx < 0.0:
                vx = -restitution * vx
        elif px > high:
            px = high
            if vx > 0.0:
                vx = -restitution * vx
    return px, py, vx, vy


@ti.func
def wall_project_2d(px, py, vx, vy, radius, e_rest, friction_mu,
                    wall_mode, wall_geometry, lo_x, lo_y, hi_x, hi_y, params):
    """Dispatch the 2-D wall: ``wall_geometry == 0`` is the original box clamp.

    Inlined into the single DEM step kernel (R10/R11); both branches preserve
    their predecessors' arithmetic, so the box default keeps its behaviour.
    """
    if wall_mode == 1:
        if wall_geometry == 0:
            low = lo_x + radius
            high = hi_x - radius
            if px < low:
                px = low
                if vx < 0.0:
                    vx = -e_rest * vx
            elif px > high:
                px = high
                if vx > 0.0:
                    vx = -e_rest * vx
            low = lo_y + radius
            high = hi_y - radius
            if py < low:
                py = low
                if vy < 0.0:
                    vy = -e_rest * vy
            elif py > high:
                py = high
                if vy > 0.0:
                    vy = -e_rest * vy
        else:
            px, py, vx, vy = pipe_project(
                px, py, vx, vy, radius, e_rest, friction_mu, params,
            )
    return px, py, vx, vy

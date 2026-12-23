"""velocityProfile — per-cell (non-uniform) inlet velocity profiles.

``boundaryCondition.<face>.flow`` with ``type: inlet`` takes one of: a built-in
name (``uniform`` / ``plug`` / ``parabolic``), a ``window`` mapping
(``{type: window, center: 0.5, width: 0.1333, edge: 0.0}``), a literal list
along tangent dim 0, or a full nested grid matching the tangent shape.

The spec compiles to a dimensionless multiplier ``m(cell)`` on the face's
tangential grid; the installed velocity is ``v_bc = m * velocity`` (``velocity``
already in lattice units, every component scaled alike).

``parabolic`` is normalised so the BULK velocity equals the declared speed; its
form follows the grid ``kind``.  ``channel`` (Cartesian duct) = 6t(1-t),
node-anchored ``t = j/(n-1)`` so the zeros land on the no-slip end nodes -- a
cell-centred parabola would leave ~0.09 U on the wall nodes, which the wall stamp
then removes (~1.5 % mass deficit at ny=20).  ``pipe`` (LBM_ax radius) = 1-t^2
with ring weights, ``t = (i+0.5)/n = r_i/R``, so the last node is fluid.
Every other spec is LITERAL: a slot jet with ``width = 2/15`` carries
``mean(m) = 2/15`` of the declared speed, and a full-width ``channel`` window
delivers ``(n-2)/n`` (end nodes are walls) -- use ``uniform`` for a flat inlet.

The grid is resolved by the loader from ``v_bc_profile[face]``
(``_config_loader._face_tangent_layout``); for LBM_ax only the axial faces
(``down`` = z=0, ``up`` = z=L) carry a profile, varying along the radius.
"""

from __future__ import annotations

import numpy as np

#: Built-in profile names accepted as a bare string.
BUILTIN_PROFILES = ("uniform", "plug", "parabolic")

#: Tangential-grid semantics (where a profile anchors its zeros): ``channel`` =
#: Cartesian duct between full-way no-slip walls, nodes ``t = j/(n-1)``,
#: 6t(1-t), plain-mean; ``pipe`` = LBM_ax radius, centres
#: ``t = (i+0.5)/n = r_i/R``, 1-t^2, ring-weighted.
PROFILE_KINDS = ("channel", "pipe")

#: Keys accepted inside a mapping spec.
_WINDOW_KEYS = ("type", "center", "width", "edge")


def _cell_centres(n: int) -> np.ndarray:
    """Cell-centre coordinates in [0, 1] (``t = (i+0.5)/n = r_i/R`` for LBM_ax,
    where the wall sits at the right face of the last cell and the last node is
    fluid).
    """
    return (np.arange(n, dtype=np.float64) + 0.5) / float(n)


def _node_coords(n: int) -> np.ndarray:
    """Node coordinates in [0, 1], endpoints inclusive -- the ``channel``
    anchoring: the Cartesian face grid spans the two no-slip end nodes, so a
    profile zero must land on ``j=0`` / ``j=n-1``.
    """
    return np.arange(n, dtype=np.float64) / float(n - 1)


def _parabolic_1d(n: int, face: str) -> np.ndarray:
    """Unit-mean parabola 6t(1-t) on the node grid (channel form).

    Zeros sit on the two end nodes and the mean is over the whole field, so the
    face flux equals the declared speed including the (no-op) wall stamp.
    """
    if n == 1:
        # Singleton tangential axis (e.g. nz=1 of a 2D face): constant.
        return np.ones(1, dtype=np.float64)
    if n == 2:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: the channel "
            "parabolic needs at least 3 tangential cells — with full-way "
            "walls both end nodes are no-slip, leaving no fluid cell "
            f"between them (got n={n})"
        )
    t = _node_coords(n)
    m = 6.0 * t * (1.0 - t)
    return m / m.mean()


def _pipe_parabolic_1d(n: int) -> np.ndarray:
    """Unit ring-weighted-mean parabola 1-t^2 on a radius (circular-pipe form).

    ``t = (i+0.5)/n`` is the normalised radius (``t == r_i/R`` exactly for
    LBM_ax) and the ring weights ``w ~ r`` make the declared ``velocity`` the
    BULK velocity -- the same contract the channel form has via its plain mean.
    The channel form is WRONG here: on a radius it peaks at mid-radius and zeroes
    the axis (measured: ring ratio stuck at ~1.84 instead of ~1.99).
    """
    t = _cell_centres(n)
    m = 1.0 - t**2
    w = t                                  # ring weights ∝ r
    return m * w.sum() / (w * m).sum()


def _window_1d(n: int, center: float, width: float, edge: float,
               node_based: bool) -> np.ndarray:
    """Top-hat along one tangent axis with an optional cosine-smoothed edge.

    ``center``/``width``/``edge`` are fractions of the full extent; inside
    ``|t - center| <= width/2`` the multiplier is 1, the ``edge`` band outside
    tapers 1 -> 0 (``edge = 0`` is a hard step).  ``node_based`` selects the
    channel anchoring (``t = j/(n-1)``, end nodes forced to 0); the pipe kind
    uses cell centres, where no end node is a wall.
    """
    if n == 1:
        return np.ones(1, dtype=np.float64)
    if node_based:
        t = _node_coords(n)
    else:
        t = _cell_centres(n)
    half = 0.5 * width
    d = np.abs(t - center) - half
    if edge <= 0.0:
        m = (d <= 0.0).astype(np.float64)
    else:
        ramp = np.clip(d / edge, 0.0, 1.0)
        smooth = 0.5 * (1.0 + np.cos(np.pi * ramp))
        m = np.where(d <= 0.0, 1.0, np.where(d < edge, smooth, 0.0))
    if node_based:
        m[0] = 0.0
        m[-1] = 0.0
    return m


def _as_explicit_array(spec, face: str) -> np.ndarray:
    """Coerce a (possibly nested) list spec into a float array, loudly."""
    try:
        arr = np.asarray(spec, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: explicit list "
            f"must be rectangular and numeric (got {type(spec).__name__}: "
            f"{exc})"
        ) from exc
    if arr.size == 0:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: explicit list "
            "is empty"
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: explicit list "
            "contains NaN/inf"
        )
    return arr


def _window_spec(spec: dict, face: str) -> tuple[float, float, float]:
    """Validate a mapping spec; return (center, width, edge)."""
    unknown = sorted(set(spec) - set(_WINDOW_KEYS))
    if unknown:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: unknown key(s) "
            f"{unknown} (expected one of {list(_WINDOW_KEYS)})"
        )
    if spec.get("type") != "window":
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: mapping spec "
            f"requires type: 'window' (got {spec.get('type')!r})"
        )
    if "width" not in spec:
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: window spec "
            "requires 'width' (fraction of the tangential extent)"
        )
    center = float(spec.get("center", 0.5))
    width = float(spec["width"])
    edge = float(spec.get("edge", 0.0))
    if not (0.0 < width <= 1.0):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: window width "
            f"must be in (0, 1] (got {width})"
        )
    if not (0.0 <= center <= 1.0):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: window center "
            f"must be in [0, 1] (got {center})"
        )
    if not (0.0 <= edge <= 1.0):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: window edge "
            f"must be in [0, 1] (got {edge})"
        )
    return center, width, edge


def parse_profile_multipliers(spec, tangent_shape, face: str = "?",
                              kind: str = "channel") -> np.ndarray:
    """Compile a ``velocityProfile`` spec into a multiplier array.

    ``tangent_shape`` is the face's tangential grid (``(ny, nz)`` for a 2D
    x-normal face, ``(nr,)`` for an LBM_ax axial face); ``face`` is used in error
    messages only.  ``kind`` = ``"channel"`` (default) or ``"pipe"`` selects the
    coordinate anchoring of the spatial forms and the ``parabolic`` form itself;
    explicit lists are literal and kind-free, windows use the kind's anchoring.
    Returns a float64 array of ``tangent_shape``.
    """
    if kind not in PROFILE_KINDS:
        raise ValueError(
            f"velocityProfile: unknown kind {kind!r} (expected one of "
            f"{list(PROFILE_KINDS)})"
        )
    shape = tuple(int(d) for d in tangent_shape)
    if not shape or any(d <= 0 for d in shape):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: degenerate "
            f"tangent grid {shape}"
        )

    if isinstance(spec, str):
        key = spec.strip().lower()
        if key in ("uniform", "plug"):
            return np.ones(shape, dtype=np.float64)
        if key == "parabolic":
            if kind == "pipe":
                if len(shape) != 1:
                    raise ValueError(
                        f"boundaryCondition.{face}.flow.velocityProfile: "
                        f"the pipe form needs a 1-D radius grid, got {shape}"
                    )
                return _pipe_parabolic_1d(shape[0])
            # Product over every tangent axis, renormalised to mean 1 so the mass
            # flux matches a flat inlet at the same declared speed.
            m = np.ones(shape, dtype=np.float64)
            for axis, n in enumerate(shape):
                broadcast = [-1 if a == axis else 1 for a in range(len(shape))]
                m = m * _parabolic_1d(n, face).reshape(broadcast)
            return m / m.mean()
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: unknown built-in "
            f"{spec!r} (expected one of {list(BUILTIN_PROFILES)})"
        )

    if isinstance(spec, bool):
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: booleans are not "
            "a multiplier spec"
        )
    if isinstance(spec, (int, float)):
        return np.full(shape, float(spec), dtype=np.float64)

    if isinstance(spec, dict):
        center, width, edge = _window_spec(spec, face)
        # The window runs along tangent dim 0 and is uniform along the rest —
        # for a 2D channel/slot that is the channel height; for LBM_ax the
        # radius.  Anything fancier (round 3D jets) uses an explicit grid.
        # NB: reshape before broadcast — (30,) does NOT broadcast onto (30, 1)
        # (trailing-axis alignment), which is exactly the 2D (ny, nz=1) shape.
        m1 = _window_1d(shape[0], center, width, edge,
                        node_based=(kind == "channel"))
        m1 = m1.reshape([-1] + [1] * (len(shape) - 1))
        return np.broadcast_to(m1, shape).astype(np.float64).copy()

    if isinstance(spec, (list, tuple)):
        arr = _as_explicit_array(spec, face)
        if arr.ndim == len(shape):
            if arr.shape != shape:
                raise ValueError(
                    f"boundaryCondition.{face}.flow.velocityProfile: list "
                    f"shape {arr.shape} != tangential grid {shape}"
                )
            return arr.copy()
        if arr.ndim == 1 and len(shape) >= 1:
            if arr.shape[0] != shape[0]:
                raise ValueError(
                    f"boundaryCondition.{face}.flow.velocityProfile: 1-D list "
                    f"has {arr.shape[0]} entries but the first tangential "
                    f"axis has {shape[0]} cells"
                )
            return np.broadcast_to(
                arr.reshape([-1] + [1] * (len(shape) - 1)), shape
            ).astype(np.float64).copy()
        raise ValueError(
            f"boundaryCondition.{face}.flow.velocityProfile: list has "
            f"{arr.ndim} dimension(s) but the tangential grid has "
            f"{len(shape)}"
        )

    raise ValueError(
        f"boundaryCondition.{face}.flow.velocityProfile: unsupported spec "
        f"type {type(spec).__name__} (expected a built-in name, a number, a "
        "list, or a window mapping)"
    )


def validate_profile_spec(spec) -> list[str]:
    """Form-only validation for ``--check-config`` (no grid shape known yet):
    returns a list of error strings, empty meaning acceptable.  Shape-dependent
    checks happen at load time in :func:`parse_profile_multipliers`.
    """
    errors: list[str] = []
    if isinstance(spec, str):
        if spec.strip().lower() not in BUILTIN_PROFILES:
            errors.append(
                f"unknown built-in {spec!r} (expected one of "
                f"{list(BUILTIN_PROFILES)})"
            )
    elif isinstance(spec, bool):
        errors.append("booleans are not a multiplier spec")
    elif isinstance(spec, (int, float)):
        if not np.isfinite(spec):
            errors.append(f"non-finite multiplier {spec!r}")
    elif isinstance(spec, dict):
        try:
            _window_spec(spec, "?")
        except ValueError as exc:
            errors.append(str(exc))
    elif isinstance(spec, (list, tuple)):
        try:
            arr = _as_explicit_array(spec, "?")
        except ValueError as exc:
            errors.append(str(exc))
        else:
            if arr.ndim not in (1, 2):
                errors.append(
                    f"list has {arr.ndim} dimension(s); at most 2 "
                    "(tangential grid) are supported"
                )
    else:
        errors.append(
            f"unsupported spec type {type(spec).__name__} (expected a "
            "built-in name, a number, a list, or a window mapping)"
        )
    return errors

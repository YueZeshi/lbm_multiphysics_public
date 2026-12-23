"""sampling.py -- sampling subsystem extracted from LBM.app.

Holds ``setup_sampling`` / ``execute_sampling``, the per-type sampler helpers (point, flux,
global/source integral), the ax boundary-ledger sampler and the generic field/axis
resolution helpers (``_resolve_field``, ``_get_physical_value``, ``_is_ax``, ...).
"""

import csv
import os

import numpy as np
import taichi as ti

# Field/axis resolution helpers; ``_VELOCITY_EXPRS`` are velocity-derived sampling
# expressions, resolved to the vector field ``v`` and interpreted (magnitude/component).
_VELOCITY_EXPRS = ("umag", "vx", "vy", "vz")


def _species_s_is_fraction(lb, field_expr):
    """use_raw_S 求解器（3D）的 ``<Specie>.S`` 是 Yall 归一化分数（非 FIX 物种），
    对其做 ρ 加权得到 phi·rho/Yall（假质量）。此类表达式应解析到 raw_S（绝对浓度
    kg/m³）并跳过 ρ 加权。"""
    if "." not in field_expr:
        return False
    obj, attr = field_expr.split(".", 1)
    if attr != "S" or obj not in getattr(lb, "specieName", []):
        return False
    if not getattr(lb, "use_raw_S", False):
        return False
    sp = lb.species[lb.specieName.index(obj)]
    return not getattr(sp, "fix", False)


def _resolve_field(lb, field_expr):
    if field_expr in _VELOCITY_EXPRS:
        return lb.v  # vector field; magnitude/component selected by expr
    if "." in field_expr:
        obj_name, attr = field_expr.split(".", 1)
        if obj_name in lb.specieName:
            idx = lb.specieName.index(obj_name)
            if _species_s_is_fraction(lb, field_expr):
                return getattr(lb.species[idx], "raw_S")
            return getattr(lb.species[idx], attr)
        elif obj_name == "TS":
            # R10: uniform ScalarFieldAPI surface — no solver-field fallback.
            return getattr(lb.TS, attr)
        elif obj_name == "TF":
            return getattr(lb.TF, attr)
    else:
        val = getattr(lb, field_expr, None)
        if val is None:
            raise ValueError(f"Unknown field: {field_expr}")
        return val
    raise ValueError(f"Unknown field: {field_expr}")


def _field_is_temperature(field_expr):
    return field_expr in ("TS.S", "TF.S")


def _is_gas_species(lb, field_expr):
    if "." not in field_expr:
        return False
    obj_name, attr = field_expr.split(".", 1)
    if attr != "S" and attr != "dS":
        return False
    if obj_name in lb.specieName:
        idx = lb.specieName.index(obj_name)
        return not lb.species[idx].fix
    return False


def _get_physical_value(lb, field_expr, field):
    """Get physical value of a field (temperature normalization); single-point queries avoid
    a full field copy — only to_numpy() for bulk ops."""
    if field_expr in _VELOCITY_EXPRS:
        try:
            arr = field.to_numpy()  # (nx, ny, nz, 3) or (nr, nz, 3)
            if field_expr == "umag":
                return np.linalg.norm(arr, axis=-1)
            return arr[..., ("vx", "vy", "vz").index(field_expr)]
        except Exception:
            pass

    if field_expr == "TS.S":
        return lb.TS.get_physical_value(field.to_numpy())
    elif field_expr == "TF.S":
        return lb.TF.get_physical_value(field.to_numpy())

    try:
        return field.to_numpy()
    except Exception:
        raise ValueError(f"Cannot convert field {field_expr} to numpy")


def _sample_field_point(lb, field_expr, field, ix, iy, iz=0):
    """Read one point without copying the full field (direct single-point query)."""
    if field_expr in _VELOCITY_EXPRS:
        vec = field[ix, iy, iz] if len(field.shape) == 3 else field[ix, iy]
        if field_expr == "umag":
            return float((vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2) ** 0.5)
        return float(vec[("vx", "vy", "vz").index(field_expr)])
    if len(field.shape) == 3:
        raw = float(field[ix, iy, iz])
    else:
        raw = float(field[ix, iy])
    if field_expr == "TS.S":
        return lb.TS.get_physical_value(raw)
    elif field_expr == "TF.S":
        return lb.TF.get_physical_value(raw)
    return raw


@ti.kernel
def batch_sample_points(
    field: ti.template(),
    locations: ti.types.vector(ti.f32),  # shape (n_points, 3) or (n_points, 2)
    n_points: int,
    results: ti.float32
) -> None:
    for i in range(n_points):
        loc = locations[i]
        ix, iy = int(loc[0]), int(loc[1])
        iz = int(loc[2]) if len(locations[i]) > 2 else 0

        if len(field.shape) == 3:
            val = float(field[ix, iy, iz])
        else:
            val = float(field[ix, iy])

        results[i] = val


def _sampling_setup_point(s, lb, field_expr):
    loc_raw = s.get("location", [0, 0])
    return {"location": [float(v) for v in loc_raw]}


def _is_ax(lb):
    """LBM_ax solver: fields are (nr, nz) 2D with a radial ring weight; ``is not None`` rather
    than ``hasattr``, since an object that only declares ``r_field = None`` is not axisymmetric."""
    return getattr(lb, "r_field", None) is not None


# 通量采样的取样面：历史上 inlet 恒为 x=0、outlet 恒为 x=nx-1（ax 为轴向两端），右进左出
# 或上下进出的算例面通量必错。现在算例可用 `face:` 显式声明；缺省保持历史行为。
_FLUX_FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
_FACE_AXIS = {"x": 0, "y": 1, "z": 2}


def _parse_flux_face(lb, item, s_type):
    """把采样项的 `face` 解析成 ``(label, axis, side)``。

    ``axis`` 是求解器场的轴号（2D/3D: x=0,y=1,z=2；ax 的 (nr,nz) 场里 z→1），``side`` 为 -1/+1。
    缺省复刻历史行为（inlet 低面 / outlet 高面）；取值不合法一律报错，不静默忽略。"""
    raw = item.get("face")
    name = item.get("name") or s_type
    if raw is None:
        if _is_ax(lb):
            return ("z-", 1, -1) if s_type == "inlet_flux" else ("z+", 1, 1)
        return ("x-", 0, -1) if s_type == "inlet_flux" else ("x+", 0, 1)
    label = str(raw).strip().lower()
    if label not in _FLUX_FACES:
        raise ValueError(
            f"sampling item {name!r}: face={raw!r} must be one of "
            f"{', '.join(_FLUX_FACES)}"
        )
    axis = _FACE_AXIS[label[0]]
    side = -1 if label.endswith("-") else 1
    if _is_ax(lb):
        if label[0] != "z":
            raise ValueError(
                f"sampling item {name!r}: face={raw!r} — axisymmetric cases only "
                "have axial faces (z- / z+); radial faces are geometry, not "
                "flow boundaries"
            )
        axis = 1  # (nr, nz) fields: the axial direction is field axis 1
    return label, axis, side


def _face_extent(lb, axis):
    """所选轴的格数。ax 的 `lb.nx`/`lb.ny` 被别名成 `nr`/`nz`，逐轴取即可。"""
    return (lb.nx, lb.ny, lb.nz)[axis]


def _face_index(lb, axis, side):
    return 0 if side < 0 else _face_extent(lb, axis) - 1


def _ax_species_boundary_ledger(lb, field_expr, face):
    """Return the exact non-FIX species boundary H ledger for LBM_ax."""
    if not (_is_ax(lb) and _is_gas_species(lb, field_expr)):
        return None
    if not hasattr(lb, "sp_boundary_H"):
        # The distribution-level boundary ledger was removed with the legacy AA scalar
        # pipeline, so ax falls back to the ring-weighted macro face flux.  That fallback is
        # NOT reconciled with the field itself: on runs/_axT150 (783 K x 150 s) the reported
        # tar flux is 1.27e-06 kg/s while a direct ring integral of specie_tar_S on the same
        # outlet plane gives 2.16e-08 (59x), and sum(specie_tar_g_*) gives 3.04e-10 (4200x).
        # Warn once per sampler so nobody books an ax species flux as a vented mass.
        import logging

        logging.getLogger("LBM.sampling").warning(
            "sampling item on an axisymmetric case requests the flux of %r, but the ax "
            "species boundary ledger is unavailable (no sp_boundary_H); the value comes from "
            "the ring-weighted macro face flux and does NOT reconcile with the field "
            "(measured 59x apart on runs/_axT150). Do not quote it as a vented mass; "
            "see docs/audit/lbm3d_vs_lbm_ax_parity_2026-11-16.md section 5.",
            field_expr,
        )
        return None
    specie_name = field_expr.split(".", 1)[0]
    specie_idx = lb.specieName.index(specie_name)
    nonfix_idx = lb._nonfix_sp_idx.index(specie_idx)
    return {
        "_boundary_H": lb.sp_boundary_H[nonfix_idx],
        "_boundary_face": face,
        "_boundary_last_H": 0.0,
        "_boundary_scale": 2.0 * np.pi * lb.dx**2,
    }


def _sampling_setup_outlet_flux(lb, field_expr, item=None):
    """Setup outlet flux sampling. Positive = net mass leaving the domain."""
    item = item or {}
    label, axis, side = _parse_flux_face(lb, item, "outlet_flux")
    extra = {
        "_vx": lb.v,
        "_outlet_ix": _face_index(lb, axis, side),
        "_face_axis": axis,
        "_face_sigma": side,
        "_face_label": label,
        "_cumulative": 0.0,
        "_last_t": -1.0,
    }
    if _is_ax(lb):
        # ax: axial faces only (see _parse_flux_face); non-FIX species use the exact ledger.
        extra["_r_field"] = np.array([lb.r_field[i] for i in range(lb.nr)])
        ledger = _ax_species_boundary_ledger(lb, field_expr, 2 if side < 0 else 3)
        if ledger is not None:
            extra.update(ledger)
    if _is_gas_species(lb, field_expr) and not _species_s_is_fraction(lb, field_expr):
        extra["_rho_ref"] = lb.rho
    return extra


def _sampling_setup_inlet_flux(lb, field_expr, item=None):
    """Setup inlet flux sampling. Positive = mass entering the domain; the inflow sense follows
    the chosen face's outward normal, so a low face works too (pre-R12 always used the high face)."""
    item = item or {}
    label, axis, side = _parse_flux_face(lb, item, "inlet_flux")
    extra = {
        "_vx": lb.v,
        "_inlet_ix": _face_index(lb, axis, side),
        "_face_axis": axis,
        "_face_sigma": side,
        "_face_label": label,
        "_cumulative": 0.0,
        "_last_t": -1.0,
    }
    if _is_ax(lb):
        # ax: inlet is the low axial face; the exact ledger is positive-outward, so it is
        # flipped below to keep the positive-inflow API.
        extra["_r_field"] = np.array([lb.r_field[i] for i in range(lb.nr)])
        ledger = _ax_species_boundary_ledger(lb, field_expr, 2 if side < 0 else 3)
        if ledger is not None:
            extra.update(ledger)
    if _is_gas_species(lb, field_expr) and not _species_s_is_fraction(lb, field_expr):
        extra["_rho_ref"] = lb.rho
    return extra


def _sampling_setup_source_integral(lb, field_expr, logger):
    specie_name = field_expr.split(".")[0]
    if specie_name in lb.specieName:
        idx = lb.specieName.index(specie_name)
        return {"_dS_field": lb.species[idx].dS, "_cumulative": 0.0, "_last_t": -1.0}
    logger.warning(f"source_integral: species '{specie_name}' not found")
    return None


def _sampling_write_header(writer, safe_name, s_type, field_expr, lb, is_gas):
    writer.writerow(
        [
            "#",
            f"LBM simulation: {lb.name}, dx={lb.dx}, dt={lb.dt}, "
            f"nx={lb.nx}, ny={lb.ny}, nz={lb.nz}",
        ]
    )
    if _field_is_temperature(field_expr):
        writer.writerow(["t (s)", f"{safe_name} (K)"])
    elif s_type in ("outlet_flux", "inlet_flux"):
        if is_gas and _is_ax(lb):
            unit = " (kg/s, distribution-ledger)"
        else:
            unit = " (kg/s)" if not is_gas else " (kg/s, rho-weighted)"
        writer.writerow(["t (s)", f"{safe_name}_flux{unit}", f"{safe_name}_cumulative (kg)"])
    elif s_type == "source_integral":
        writer.writerow(["t (s)", f"{safe_name}_rate (kg/s)", f"{safe_name}_cumulative (kg)"])
    elif field_expr in _VELOCITY_EXPRS:
        writer.writerow(["t (s)", f"{safe_name} (LU)"])
    else:
        unit = "" if not is_gas else " (rho-weighted)"
        writer.writerow(["t (s)", f"{safe_name}{unit}"])


def _clear_sampling_csv(output_dir):
    """删掉 `output_dir` 里的采样 CSV，返回删除个数（目录本身保留）。

    只清自己写的东西：`sampling.output_dir` 常常是 vtk/ckpt/snap 的公共父目录，删整棵树会
    连带删掉别的 sink（2026-11-15 实测过一次新树第 0 步 VTK 导出崩、checkpoint 被清）。
    """
    if not os.path.isdir(output_dir):
        return 0
    cleared = 0
    for name in os.listdir(output_dir):
        if not name.lower().endswith(".csv"):
            continue
        try:
            os.remove(os.path.join(output_dir, name))
        except OSError:
            continue
        cleared += 1
    return cleared


def setup_sampling(config, lb, logger, restart=False):
    """Parse sampling config, initialize CSV files, return sampler list."""
    samplers = []
    sampling_root = config.get("sampling")
    if sampling_root is None:
        return samplers

    output_dir = sampling_root.get("output_dir", "output/sampling")
    default_interval = sampling_root.get("interval", 1.0)
    items = sampling_root.get("items", [])

    if sampling_root.get("clear", False) and not restart:
        # 只删采样自己写的 CSV，不删目录树：本族配置把 `sampling.output_dir` 指到
        # vtk/ckpt/snap 的公共父目录，早先的 `safe_rmtree(output_dir)` 会把兄弟目录一起
        # 删掉（2026-11-15 实测：新树第 0 步 vtk 导出抛 FileNotFoundError，ckpt 也丢）。
        cleared = _clear_sampling_csv(output_dir)
        if cleared:
            logger.info(f"Sampling directory cleared ({cleared} CSV): {output_dir}")

    os.makedirs(output_dir, exist_ok=True)

    for s in items:
        s_type = s.get("type", "point")
        field_expr = s.get("field", "rho")
        # 可选的 name 区分同一 field 的多个采样项（如中心 vs 表面的 TS.S）；缺省用 field expr。
        safe_name = (s.get("name") or field_expr).replace("/", "_").replace(".", "_")
        path = os.path.join(output_dir, f"{safe_name}_{s_type}.csv")

        try:
            field = _resolve_field(lb, field_expr)
        except (ValueError, AttributeError) as e:
            logger.warning(f"Sampling '{field_expr}': {e}")
            continue

        extra = {}
        if s_type == "point":
            extra = _sampling_setup_point(s, lb, field_expr)
        elif s_type == "outlet_flux":
            # 传整个采样项：_parse_flux_face 需要 item["face"] 才能按所选面取索引。
            extra = _sampling_setup_outlet_flux(lb, field_expr, s)
        elif s_type == "inlet_flux":
            extra = _sampling_setup_inlet_flux(lb, field_expr, s)
        elif s_type == "source_integral":
            extra = _sampling_setup_source_integral(lb, field_expr, logger)
            if extra is None:
                continue

        mode = "a" if restart else "w"
        f = open(path, mode, newline="")
        writer = csv.writer(f)
        if mode == "w":
            is_gas = _is_gas_species(lb, field_expr)
            _sampling_write_header(writer, safe_name, s_type, field_expr, lb, is_gas)
        f.flush()

        sampler = {
            "type": s_type,
            "field_expr": field_expr,
            "field": field,
            "path": path,
            "file": f,
            "writer": writer,
            "location": extra.get("location"),
            "dx": lb.dx,
            "dt": lb.dt,
            "nz": lb.nz,
            "last_tick": -1,
            "interval": s.get("interval", default_interval),
            "logger": logger,
            **extra,
        }
        if s_type in ("global_integral", "source_integral") and _is_ax(lb):
            # ax ring-weighted volume elements: mass = sum(S * 2*pi*r*dx^2). The generic
            # dx^2/dx^3 convention is Cartesian and mis-scales ax integrals (169.65 on the
            # 879 K macro-TGA geometry); two integral samplers must agree on cell volume.
            sampler["_ax_rings"] = np.asarray(lb.r_field.to_numpy())
        if (
            s_type in ("global_integral", "point")
            and _is_gas_species(lb, field_expr)
            and not _species_s_is_fraction(lb, field_expr)
        ):
            sampler["_rho_ref"] = lb.rho
        samplers.append(sampler)
        face_note = f", face={sampler['_face_label']}" if "_face_label" in sampler else ""
        logger.info(
            f"Sampling '{safe_name}': type={s_type}, "
            f"interval={sampler['interval']}s{face_note}"
        )

    return samplers


def _sampling_cell_vol(s):
    """Cell volume for integral samplers (dx^2, or dx^3 when nz>1)."""
    cell_vol = s["dx"] ** 2
    if s.get("nz", 1) > 1:
        cell_vol *= s["dx"]
    return cell_vol


def _sampling_write_row(s, t_physical, *values):
    """Write [t, v1, ...] row with fixed scientific formatting."""
    s["writer"].writerow([f"{t_physical:.6e}", *(f"{v:.10e}" for v in values)])


def _sample_global_integral(s, arr, t_physical):
    """Volume-integrated scalar (optionally rho-weighted)."""
    if "_ax_rings" in s:
        # ax: volume element of ring i is 2*pi*r_i*dx^2; the generic Cartesian cell volume
        # under-counts ax inventories by a geometry-dependent factor (16x on the 3 mm sphere).
        ring_vol = 2.0 * np.pi * s["_ax_rings"] * s["dx"] ** 2
        vol = np.broadcast_to(ring_vol[:, None], arr.shape)
        if "_rho_ref" in s:
            value = float(np.sum(arr * s["_rho_ref"].to_numpy() * vol))
        else:
            value = float(np.sum(arr * vol))
        _sampling_write_row(s, t_physical, value)
        return
    cell_vol = _sampling_cell_vol(s)
    if "_rho_ref" in s:
        rho_arr = s["_rho_ref"].to_numpy()
        value = float(np.sum(arr * rho_arr) * cell_vol)
    else:
        value = float(np.sum(arr) * cell_vol)
    _sampling_write_row(s, t_physical, value)


def _sample_point_value(s, lb, t_physical):
    loc = s["location"]
    ix = int(round(loc[0] / s["dx"]))
    iy = int(round(loc[1] / s["dx"]))
    iz = int(round(loc[2] / s["dx"])) if len(loc) >= 3 else 0
    ix = max(0, min(lb.nx - 1, ix))
    iy = max(0, min(lb.ny - 1, iy))
    if len(s["field"].shape) == 3:
        iz = max(0, min(lb.nz - 1, iz))
    value = _sample_field_point(lb, s["field_expr"], s["field"], ix, iy, iz)
    if "_rho_ref" in s:
        rho_val = _sample_field_point(lb, "rho", s["_rho_ref"], ix, iy, iz)
        value *= rho_val
    _sampling_write_row(s, t_physical, value)


def _face_flux_scale(s):
    """Per-cell face-element scale for Cartesian flux samplers: 2D faces are line segments (unit
    thickness) => dx^2/dt, 3D => dx^3/dt; ax ring weighting stays in its own branches."""
    scale = s["dx"] ** 2 / s["dt"]
    if s.get("nz", 1) > 1:
        scale *= s["dx"]
    return scale


def _face_flux_kernel(lb, s, face_ix, face_side):
    """Face flux via the solver's face_flux kernel (physical units)."""
    use_rho = 1 if "_rho_ref" in s else 0
    rho_arg = s["_rho_ref"] if "_rho_ref" in s else lb.rho
    return float(
        lb.face_flux(s["field"], s["_vx"], rho_arg, face_ix, face_side, use_rho)
    ) * _face_flux_scale(s)


def _face_flux_manual(s, arr, face_ix, inlet, axis=0, sigma=1):
    """Fallback face flux summed over the face plane from numpy arrays.

    ``axis`` picks the face normal (0/1/2; the caller maps ax's axial direction to 1) and
    ``sigma`` its outward sign (+1 high face, -1 low face). outlet: Σ S·(σ·v)·scale, positive
    = net mass leaving; inlet: Σ S·(-σ·v)·scale over inward-pointing cells. ax: faces are the
    axial z-faces (j=0 / j=nz-1) with the ring weight of each radial row — flux = Σ_i
    ρ·S[i,j]·v_z[i,j]·2π·r_i·dx²/dt [kg/s]; the Cartesian S·vx·dx³/dt would index out of bounds
    and drop the radial weighting.
    """
    if "_r_field" in s:
        v_arr = s["_vx"].to_numpy()  # (nr, nz, 3): v[...,1] is the axial vel
        r_row = s["_r_field"]  # (nr,) ring radii (m)
        rho_arr = s["_rho_ref"].to_numpy() if "_rho_ref" in s else None
        flux = 0.0
        for i in range(arr.shape[0]):
            S_val = float(arr[i, face_ix])
            if rho_arr is not None:
                S_val *= float(rho_arr[i, face_ix])
            ring = 2.0 * np.pi * float(r_row[i]) * s["dx"] ** 2 / s["dt"]
            # v_n is the velocity along the OUTWARD normal, so the inlet test is
            # sigma-independent and matches the Cartesian branch below.  Before this the ax
            # branch hardcoded `vz < 0` as "inflow", which is only the high-face case: on the
            # default ax inlet (`z-`, sigma=-1) it booked the *reverse* flow and dropped the
            # whole carrier-gas inflow.  On runs/cf_t03_2026-12-02/T736_p3 that read
            # 1.77e-07 kg/s against a true 8.99e-05 (508x low), so rho_inlet_flux.csv was
            # really the backflow integral (1.28e-04) while the through-flow was 5.8e-02.
            v_n = sigma * float(v_arr[i, face_ix][1])
            if inlet:
                if v_n < 0.0:
                    flux += S_val * (-v_n) * ring
            else:
                flux += S_val * v_n * ring
        return flux

    v_arr = s["_vx"].to_numpy()
    rho_arr = s["_rho_ref"].to_numpy() if "_rho_ref" in s else None
    scale = _face_flux_scale(s)

    def _cell(cell):
        S_val = float(arr[cell])
        if rho_arr is not None:
            S_val *= float(rho_arr[cell])
        v_n = sigma * float(v_arr[cell + (axis,)])  # along the outward normal
        if inlet:
            return S_val * (-v_n) * scale if v_n < 0 else 0.0
        return S_val * v_n * scale

    ndim = len(arr.shape)
    if ndim == 2:
        # Legacy (nx, ny) array: only an x-normal face is meaningful here.
        return sum(_cell((face_ix, j)) for j in range(arr.shape[1]))

    others = [d for d in range(ndim) if d != axis]
    flux = 0.0
    for i0 in range(arr.shape[others[0]]):
        for i1 in range(arr.shape[others[1]]):
            idx = [0] * ndim
            idx[axis] = face_ix
            idx[others[0]] = i0
            idx[others[1]] = i1
            flux += _cell(tuple(idx))
    return flux


def _accumulate_flux_row(s, flux, t_physical):
    """Time-integrate flux into s['_cumulative'] and write the row.

    The flux is only *sampled* at write time, so the integral over the gap between two samples
    is a quadrature choice.  The previous rule was a **right-endpoint rectangle**
    (`cum += flux_new * dt`), which over-counts a *rising* flux: on
    `runs/park6_six/T783_3d150` the trapezoidal value is only 0.87x (tar) / 0.89x (syngas) of
    the stored one, i.e. the sampled cumulative overstated venting by ~12 % across ignition.
    The trapezoidal rule uses both endpoints and is exact for a linear ramp, and it never needs
    the flux at a time that was not sampled.

    This does NOT resolve the species-ledger sign mismatch (3D -1.0 % vs ax +2.9 %): with the
    trapezoid the 3D vented term drops 6.893e-05 -> 6.110e-05 kg, moving the closure to about
    -1.15 %, slightly further from zero.  The mismatch has another cause.
    """
    dt_actual = t_physical - s["_last_t"]
    if s["_last_t"] >= 0 and dt_actual > 0:
        previous = s.get("_last_flux")
        if previous is None:
            previous = flux
        s["_cumulative"] += 0.5 * (previous + flux) * dt_actual
    s["_last_flux"] = flux
    s["_last_t"] = t_physical
    _sampling_write_row(s, t_physical, flux, s["_cumulative"])


def _sample_ax_boundary_ledger(s, t_physical, inlet):
    """Sample exact cumulative mass and interval flux from an LBM_ax ledger."""
    total_H = float(s["_boundary_H"][s["_boundary_face"]])
    delta_H = total_H - s["_boundary_last_H"]
    dt_actual = t_physical - s["_last_t"]
    sign = -1.0 if inlet else 1.0
    cumulative = sign * total_H * s["_boundary_scale"]
    flux = 0.0
    if s["_last_t"] >= 0.0 and dt_actual > 0.0:
        flux = sign * delta_H * s["_boundary_scale"] / dt_actual
    s["_boundary_last_H"] = total_H
    s["_last_t"] = t_physical
    s["_cumulative"] = cumulative
    _sampling_write_row(s, t_physical, flux, cumulative)


def _sample_face_flux(s, lb, arr, t_physical, ix_key, face_side, inlet):
    """Face flux sampler shared by outlet_flux/inlet_flux.

    ``axis``/``sigma`` come from ``_parse_flux_face``; the Taichi ``face_flux`` kernel hardcodes
    the x normal with positive-outward sign, so every other face goes through the numpy path."""
    if "_boundary_H" in s:
        _sample_ax_boundary_ledger(s, t_physical, inlet)
        return
    axis = s.get("_face_axis", 0)
    sigma = s.get("_face_sigma", 1)
    streamwise_x = axis == 0 and sigma == 1
    if streamwise_x and hasattr(lb, "face_flux") \
            and not _field_is_temperature(s["field_expr"]) and not _is_ax(lb):
        flux = _face_flux_kernel(lb, s, s[ix_key], face_side)
    else:
        flux = _face_flux_manual(s, arr, s[ix_key], inlet, axis=axis, sigma=sigma)
    _accumulate_flux_row(s, flux, t_physical)


def _sample_source_integral(s, lb, t_physical):
    """Integrated source term dS -> kg/s rate and cumulative mass.

    ax uses the SAME ring volume element as `_sample_global_integral` (`2*pi*r*dx^2`); the
    Cartesian `dx^3` path puts the production ledger on a different footing from the inventory
    ledger by a geometry-dependent factor (169.65 on the 879 K macro-TGA geometry) — that is
    what made the first closure attempt read 32.75. The `sum_field` fast path is kept for the
    non-ax case (no PER-CELL volume); dropping it is a silent perf regression.
    """
    if "_ax_rings" in s:
        dS_arr = s["_dS_field"].to_numpy()
        vol = np.broadcast_to(
            (2.0 * np.pi * s["_ax_rings"] * s["dx"] ** 2)[:, None], dS_arr.shape)
        mass_step = float(np.sum(dS_arr * vol))
    else:
        cell_vol = _sampling_cell_vol(s)
        if hasattr(lb, "sum_field"):
            mass_step = float(lb.sum_field(s["_dS_field"])) * cell_vol
        else:
            dS_arr = s["_dS_field"].to_numpy()
            mass_step = float(np.sum(dS_arr) * cell_vol)
    rate_kg_s = mass_step / lb.dt
    dt_actual = t_physical - s["_last_t"]
    if s["_last_t"] >= 0 and dt_actual > 0:
        # Trapezoid across samples, NOT the right-endpoint rectangle. Under ignition the source
        # grows ~1.4x per sampling interval, so the rectangle rule (rate at the END of the
        # interval multiplied by the whole interval) over-counts the book by 20-30 %; that
        # phantom surplus was read as lost species mass for several rounds (closed-domain 26 s
        # A/B: rectangle 0.7525 vs trapezoid 0.9801 of the measured inventory change).
        previous = s.get("_last_rate", rate_kg_s)
        s["_cumulative"] += 0.5 * (previous + rate_kg_s) * dt_actual
    s["_last_rate"] = rate_kg_s
    s["_last_t"] = t_physical
    _sampling_write_row(s, t_physical, rate_kg_s, s["_cumulative"])


def _execute_sampler(s, lb, t_physical):
    kernel_flux = (
        s["type"] in ("outlet_flux", "inlet_flux")
        and hasattr(lb, "face_flux")
        and not _field_is_temperature(s["field_expr"])
        and not _is_ax(lb)
        # the kernel is x-normal / outward-positive only (see _sample_face_flux)
        and s.get("_face_axis", 0) == 0
        and s.get("_face_sigma", 1) == 1
    )
    exact_boundary_flux = "_boundary_H" in s
    arr = None
    # `source_integral` integrates the species' own dS field, so it must NOT resolve `field_expr`
    # as an inventory field: doing so raises "Unknown field: <species>" for the natural spelling
    # `field: wood` and the item was silently dropped (no CSV at all). The dS handle is bound by
    # `_sampling_setup_source_integral` instead.
    if (s["type"] not in ("point", "source_integral")
            and not kernel_flux and not exact_boundary_flux):
        arr = _get_physical_value(lb, s["field_expr"], s["field"])

    if s["type"] == "global_integral":
        _sample_global_integral(s, arr, t_physical)
    elif s["type"] == "point":
        _sample_point_value(s, lb, t_physical)
    elif s["type"] == "outlet_flux":
        _sample_face_flux(s, lb, arr, t_physical, "_outlet_ix", 0, inlet=False)
    elif s["type"] == "inlet_flux":
        _sample_face_flux(s, lb, arr, t_physical, "_inlet_ix", 1, inlet=True)
    elif s["type"] == "source_integral":
        _sample_source_integral(s, lb, t_physical)


def execute_sampling(samplers, lb, t_physical, tLattice):
    """Execute sampling: write data points meeting interval threshold.

    Only the samplers that actually fired are flushed — flushing every file every step was one
    write syscall per sampler per step of pure hot-path overhead (tens of percent of wall time)."""
    written = []
    for s in samplers:
        interval_steps = s.get("_interval_steps")
        if interval_steps is None:
            interval_steps = max(1, int(round(s["interval"] / lb.dt)))
            s["_interval_steps"] = interval_steps
        if tLattice % interval_steps != 0:
            continue
        if tLattice == s["last_tick"]:
            continue
        s["last_tick"] = tLattice

        try:
            _execute_sampler(s, lb, t_physical)
        except Exception as e:
            logger = s.get("logger")
            if logger is not None:
                logger.warning(f"Sampling '{s.get('field_expr', '?')}' failed: {e}")
            continue
        if "file" in s:
            written.append(s)
    for s in written:
        s["file"].flush()


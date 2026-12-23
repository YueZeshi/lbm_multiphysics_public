"""Pass criteria and metric reduction for the DEM validation gates.

Role:
    Turn raw field snapshots into a small set of ``Check`` records whose
    tolerances are stated, printed and quotable in an evidence report. The
    module is numpy-only: the same reduction can be replayed offline on a JSON
    snapshot without importing ``DEM`` or Taichi.
Callers:
    tests/dem/_gates.py, tests/dem/run_benchmarks.py,
    tests/dem/test_dem_metrics_selftest.py
"""

import numpy as np

REL_TOL = 1e-9


class Check:
    """One pass criterion: a measured ``value`` against ``target`` +- ``tol``.

    ``kind == "rel"`` compares ``|value - target| / |target|`` (target must be
    non-zero); ``kind == "abs"`` compares ``|value - target|``; ``kind ==
    "bound"`` only requires ``value <= target`` (a measured upper bound such as
    a penetration depth). Every check carries the unit so the printed table is
    readable without the case file.
    """

    def __init__(self, name, value, target, tol, unit="", kind="abs", note=""):
        self.name = str(name)
        self.value = float(value)
        self.target = float(target)
        self.tol = float(tol)
        self.unit = str(unit)
        self.kind = str(kind)
        self.note = str(note)
        if self.kind == "rel" and abs(self.target) < REL_TOL:
            raise ValueError(f"{name}: relative check needs a non-zero target")
        if not np.isfinite(self.value):
            raise ValueError(f"{name}: value {self.value!r} is not finite")
        if self.tol < 0.0:
            raise ValueError(f"{name}: negative tolerance")

    @property
    def error(self):
        if self.kind == "bound":
            return max(0.0, self.value - self.target)
        if self.kind == "min":
            return max(0.0, self.target - self.value)
        if self.kind == "rel":
            return abs(self.value - self.target) / abs(self.target)
        return abs(self.value - self.target)

    @property
    def ok(self):
        return bool(self.error <= self.tol)

    def as_dict(self):
        return {
            "name": self.name,
            "value": self.value,
            "target": self.target,
            "tol": self.tol,
            "unit": self.unit,
            "kind": self.kind,
            "error": self.error,
            "ok": self.ok,
            "note": self.note,
        }

    def __repr__(self):
        return f"Check({self.name!r}, value={self.value:.6g}, ok={self.ok})"


def format_checks(checks):
    """Render checks as one aligned table (header included)."""
    lines = [f"{'check':34s} {'value':>13s} {'target':>13s} {'err':>10s} ok  unit"]
    for chk in checks:
        lines.append(
            f"{chk.name:34s} {chk.value:13.6g} {chk.target:13.6g} "
            f"{chk.error:10.2e} {'PASS' if chk.ok else 'FAIL':4s} {chk.unit}"
        )
    return "\n".join(lines)


def failed(checks):
    """Names of the failing checks, in order."""
    return [chk.name for chk in checks if not chk.ok]


def assert_checks(checks, label):
    """Raise ``AssertionError`` listing every failure, or return ``checks``."""
    bad = failed(checks)
    if bad:
        raise AssertionError(f"{label}: {len(bad)} check(s) failed -> {bad}\n{format_checks(checks)}")
    return checks


def freefall_metrics(pos, vel, *, x0, v0, g, t):
    """Max-norm position/velocity error against the exact constant-g trajectory.

    ``pos``/``vel`` are ``(N, ndim)``; ``x0``/``v0`` may be one row (N == 1) or
    per-particle. The reference velocity leg is what proves the gate is live:
    a frozen particle reproduces ``x0`` but not ``x0 + v0*t + g*t^2/2``.
    """
    pos = np.asarray(pos, dtype=np.float64)
    vel = np.asarray(vel, dtype=np.float64)
    x_ref, v_ref = _oracle_freefall(x0, v0, g, t)
    return {
        "t": float(t),
        "pos_err": float(np.max(np.abs(pos - x_ref))),
        "vel_err": float(np.max(np.abs(vel - v_ref))),
        "disp": float(np.max(np.abs(x_ref - np.asarray(x0, dtype=np.float64)))),
        "speed": float(np.max(np.abs(v_ref))),
    }


def _oracle_freefall(x0, v0, g, t):
    from tests.dem._oracle import freefall

    return freefall(x0, v0, g, t)


def restitution_metrics(pre, post, *, e, m1, m2, normal, tangent=None):
    """Measure a two-body restitution against the analytic pair.

    ``pre`` and ``post`` are ``(2, ndim)`` snapshots: row 0 = particle 1
    (incoming), row 1 = particle 2 (initially at rest). Returns the measured
    coefficient, both post-impact velocities and the momentum/energy closures.
    ``tangent`` (if given) also measures the tangential slip, which the Coulomb
    gate bounds by ``mu*(1+e)*|v_n|/2``.
    """
    from tests.dem._oracle import kinetic_energy, restitution_pair

    pre = np.asarray(pre, dtype=np.float64)
    post = np.asarray(post, dtype=np.float64)
    n_hat = _unit(normal)
    v1_pre = float(np.dot(pre[0], n_hat))
    v2_pre = float(np.dot(pre[1], n_hat))
    v1_post = float(np.dot(post[0], n_hat))
    v2_post = float(np.dot(post[1], n_hat))
    e_ref1, e_ref2 = restitution_pair(v1_pre, v2_pre, m1, m2, e)
    e_meas = (v2_post - v1_post) / (v1_pre - v2_pre) if abs(v1_pre - v2_pre) > 1e-15 else np.nan
    p_pre = float(m1) * pre[0] + float(m2) * pre[1]
    p_post = float(m1) * post[0] + float(m2) * post[1]
    p_scale = float(m1) * abs(v1_pre) + float(m2) * abs(v2_pre)
    ke_pre = kinetic_energy(m1, pre[0]) + kinetic_energy(m2, pre[1])
    ke_post = kinetic_energy(m1, post[0]) + kinetic_energy(m2, post[1])
    out = {
        "e_meas": float(e_meas),
        "v1_post": v1_post,
        "v2_post": v2_post,
        "v1_ref": float(e_ref1),
        "v2_ref": float(e_ref2),
        "momentum_err": float(np.linalg.norm(p_post - p_pre) / p_scale) if p_scale > 0 else 0.0,
        "energy_ratio": float(ke_post / ke_pre) if ke_pre > 0 else np.nan,
        "energy_ref": float(0.5 * (1.0 + float(e) ** 2)),
    }
    if tangent is not None:
        t_hat = _unit(tangent)
        dv1 = post[0] - pre[0]
        out["dv_t_1"] = float(np.dot(dv1, t_hat))
        rel_pre = float(np.dot(pre[1] - pre[0], t_hat))
        rel_post = float(np.dot(post[1] - post[0], t_hat))
        out["dv_t_rel"] = rel_post - rel_pre
        out["v_n"] = abs(v1_pre - v2_pre)
    return out


def coulomb_metrics(dv_t, mu, e, v_n):
    """Tangential slip against the Cundall-Strack cap ``mu*(1+e)*v_n/2``.

    Returns the cap, the measured slip and the relative distance to the cap. A
    sub-cap measurement is only conclusive when the predicted elastic slip is
    *larger* than the cap, which the gate asserts separately.
    """
    cap = float(mu) * (1.0 + float(e)) * float(v_n) / 2.0
    rel = abs(float(dv_t) - cap) / cap if cap > 0 else np.inf
    return {"cap": cap, "dv_t": float(dv_t), "rel": rel, "tol": 0.10}


def momentum_ledger_metrics(dp_particle, dp_fluid, *, floor):
    """Closure of the two-way momentum ledger on a periodic box.

    ``dp_particle`` and ``dp_fluid`` are physical momenta (kg*m/s) of the same
    control volume; the residual is normalised by the largest signals so a
    zero-signal run cannot pass by dividing by a tiny number.
    """
    dp_particle = np.asarray(dp_particle, dtype=np.float64)
    dp_fluid = np.asarray(dp_fluid, dtype=np.float64)
    if dp_particle.shape != dp_fluid.shape:
        raise ValueError(f"shape mismatch: {dp_particle.shape} vs {dp_fluid.shape}")
    residual = dp_fluid + dp_particle
    scale = max(float(np.max(np.abs(dp_fluid))), float(np.max(np.abs(dp_particle))), float(floor))
    return {
        "residual": float(np.max(np.abs(residual))),
        "scale": scale,
        "rel": float(np.max(np.abs(residual)) / scale),
        "particle": float(np.max(np.abs(dp_particle))),
        "fluid": float(np.max(np.abs(dp_fluid))),
    }


def wall_penetration(pos, radii, *, axis, limit):
    """Deepest wall crossing ``min(coord - r)`` (``axis=0`` bottom wall).

    Negative values mean penetration; the gate bounds it relatively to the
    particle radius and additionally checks the normal velocity is dead.
    """
    pos = np.asarray(pos, dtype=np.float64)
    radii = np.asarray(radii, dtype=np.float64)
    clearance = pos[:, axis] - radii
    return {
        "min_clearance": float(np.min(clearance)),
        "max_penetration": float(np.max(np.maximum(0.0, -clearance))),
        "rel_penetration": float(np.max(np.maximum(0.0, -clearance) / radii)),
        "limit": float(limit),
    }


def max_pair_overlap(radii, centers):
    """Largest soft-contact overlap ``r_i + r_j - |x_i - x_j|`` (metres).

    The contact model is a linear spring, so a static bed always carries a small
    overlap ``delta ~ F/k``; the registered V3.4 criterion bounds it relative to
    the touching distance ``r_i + r_j``.  ``O(n^2/2)`` with one vectorised block
    per particle: ``n`` is a few hundred, so it costs microseconds and, unlike a
    neighbour list, it cannot hide a pair behind a stale cell.
    """
    radii = np.asarray(radii, dtype=np.float64).reshape(-1)
    centers = np.asarray(centers, dtype=np.float64)
    worst = 0.0
    worst_rel = 0.0
    touching = 0
    for i in range(radii.size - 1):
        delta = centers[i + 1:] - centers[i]
        dist = np.sqrt(np.einsum("ij,ij->i", delta, delta))
        gap = np.maximum(radii[i] + radii[i + 1:] - dist, 0.0)
        touching += int(np.count_nonzero(gap > 0.0))
        k = int(np.argmax(gap))
        if gap[k] > worst:
            worst = float(gap[k])
            worst_rel = float(gap[k] / (radii[i] + radii[i + 1 + k]))
    return {
        "max_pair_overlap": worst,
        "max_pair_overlap_rel": worst_rel,
        "touching_pairs": touching,
    }


def packing_metrics(radii, centers, ndim, base, *, fraction=0.03):
    """Bed geometry, porosity and a settling indicator for a relaxed packing."""
    from tests.dem._oracle import bed_porosity, bed_top

    top = bed_top(centers, radii, fraction=fraction)
    eps, phi, solid = bed_porosity(radii, ndim, base=base, height=top)
    metrics = {
        "n": int(np.asarray(radii).size),
        "top": top,
        "epsilon": eps,
        "phi": phi,
        "solid": solid,
        "bed_volume": float(base * top),
        "fraction": float(fraction),
    }
    metrics.update(max_pair_overlap(radii, centers))
    return metrics


def settle_metrics(vel, *, radius_min, gravity, factor=0.01):
    """Kinetic settling indicator: ``v_rms`` against ``factor*sqrt(g*2R_min)``."""
    vel = np.asarray(vel, dtype=np.float64)
    v_rms = float(np.sqrt(np.mean(np.sum(vel * vel, axis=1))))
    scale = float(np.sqrt(abs(gravity) * 2.0 * radius_min))
    return {
        "v_rms": v_rms,
        "v_scale": scale,
        "ratio": v_rms / scale if scale > 0 else np.inf,
        "threshold": float(factor),
    }


def _unit(vector):
    vec = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(vec))
    if norm < 1e-15:
        raise ValueError("zero-length direction")
    return vec / norm

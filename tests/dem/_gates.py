"""Gate bodies for the DEM validation set.

Role:
    Drive ``DEM`` through the adapter in ``tests/dem/_api.py`` and reduce
    the result with ``tests/dem/_metrics.py``. Every gate returns a serialisable
    report (status, checks, metrics, live particle count, adapter notes) so the
    same body feeds pytest, the evidence runner and the review table.
Callers:
    tests/dem/test_dem_*.py, tests/dem/run_benchmarks.py
"""

import tempfile
from pathlib import Path

import numpy as np

from tests.dem import _api
from tests.dem._metrics import (
    Check,
    coulomb_metrics,
    freefall_metrics,
    momentum_ledger_metrics,
    packing_metrics,
    restitution_metrics,
    settle_metrics,
    wall_penetration,
)
from tests.dem._oracle import contact_time, effective_mass, particle_mass

CHUNK = 50  # DEM steps advanced per observation chunk
SETTLE_FACTOR = 0.05  # v_rms / sqrt(g*2R_min) considered "at rest"
CONTACT_FRAMES = 80.0  # frames per contact period the pair gates must resolve
SLIP_FLOOR = 1e-4  # absolute slip allowance for the mu=0 control below (m/s)


def _report(gate, ndim, checks, metrics, note=""):
    status = "PASS" if all(chk.ok for chk in checks) else "FAIL"
    return {
        "gate": gate,
        "ndim": int(ndim),
        "status": status,
        "checks": [chk.as_dict() for chk in checks],
        "metrics": {k: (float(v) if isinstance(v, (int, float, np.number)) else v) for k, v in metrics.items()},
        "n_particles": int(metrics.get("n", 0)),
        "note": note,
        "adaptations": list(_api.ADAPTATIONS),
    }


def format_report(report):
    """Render one gate report as a fixed-width table (header included)."""
    lines = [
        f"[{report['gate']}] {report['status']}  ndim={report['ndim']}  "
        f"n_particles={report.get('n_particles', 0)}  {report.get('note', '')}".rstrip()
    ]
    lines.append(f"{'check':34s} {'value':>13s} {'target':>13s} {'err':>10s} ok   unit")
    for chk in report.get("checks", []):
        lines.append(
            f"{chk['name']:34s} {chk['value']:13.6g} {chk['target']:13.6g} "
            f"{chk['error']:10.2e} {'PASS' if chk['ok'] else 'FAIL':4s} {chk['unit']}"
        )
    return "\n".join(lines)


def _skip(gate, ndim, reason):
    return {
        "gate": gate,
        "ndim": int(ndim),
        "status": "SKIP",
        "checks": [],
        "metrics": {},
        "n_particles": 0,
        "note": reason,
        "adaptations": list(_api.ADAPTATIONS),
    }


_THREAD_ENV = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "TI_CPU_MULTI_THREAD",
)


def ensure_taichi(arch=None):
    """Initialize Taichi once per process (pytest's conftest already did it).

    The evidence runner runs each gate in a bare interpreter, where an
    uninitialized runtime turns every field allocation into a hard abort. The
    thread caps are the R07 defaults, applied before ``ti.init``. ``arch=None``
    keeps the historical CPU path; ``DEM_TI_ARCH`` lets a subprocess gate ask
    for an explicit backend without changing any call site.
    """
    import os

    import taichi as ti

    from DEM._backend import check_runtime_arch, resolve_arch

    for name in _THREAD_ENV:
        os.environ.setdefault(name, "1")
    requested = resolve_arch(os.environ.get("DEM_TI_ARCH") or arch)
    if getattr(ti.lang.impl.get_runtime(), "prog", None) is None:
        if requested is None:
            ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f32)
        else:
            ti.init(arch=requested, cpu_max_num_threads=1, default_fp=ti.f32)
    return check_runtime_arch(os.environ.get("DEM_TI_ARCH") or arch)


def _begin():
    ensure_taichi()
    _api.ADAPTATIONS.clear()
    return _api.dem_available()


def _advance(system, steps, chunk=CHUNK):
    done = 0
    while done < steps:
        move = min(chunk, steps - done)
        _api.step(system, move)
        done += move


# --------------------------------------------------------------------------- #
# 1. free fall
# --------------------------------------------------------------------------- #
def gate_freefall(ndim=2, dt=1e-5, steps=5000, seed=7, coupler=None):
    """Constant gravity in vacuum against the exact quadratic trajectory."""
    if not _begin():
        return _skip("freefall", ndim, "DEM not importable")
    gravity = np.zeros(ndim)
    gravity[1] = -9.81
    v0 = np.zeros(ndim)
    v0[: min(ndim, 3)] = (0.3, 0.2, 0.1)[: min(ndim, 3)]
    x0 = np.full(ndim, 0.005)
    system = _api.new_system(ndim=ndim, max_particles=1, dt=dt, seed=seed)
    _api.set_material(system, {"restitution": 0.5, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, gravity)
    # The ballistic path runs 0.015 m along x from x0=0.005 m, so a 0.02 m box
    # would bounce the probe off the +x wall at t=0.049 s and the exact
    # quadratic reference would no longer apply. 0.05 m keeps it in free flight.
    _api.set_domain(system, np.zeros(ndim), np.full(ndim, 0.05))
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, x0.reshape(1, -1), v0.reshape(1, -1), np.full(1, 2.5e-4), 2500.0)
    if coupler is not None:
        _api.set_coupler(system, coupler)
    _advance(system, steps, chunk=250)
    snap = _api.snapshot(system)
    t = float(snap.get("time", dt * steps))
    met = freefall_metrics(snap["pos"], snap["vel"], x0=x0, v0=v0, g=gravity, t=t)
    drop = max(met["disp"], 1e-12)
    moved = float(np.linalg.norm(np.asarray(snap["pos"], dtype=np.float64)[0] - x0))
    checks = [
        Check("n_particles", snap["n"], 1, 0, "1", "abs"),
        Check("reference_drop", drop, 1e-3, 0, "m", "min"),
        Check("particle_moved", moved, 0.5 * drop, 0, "m", "min"),
        Check("position_err_over_drop", met["pos_err"] / drop, 0.0, 1e-4, "1", "abs"),
        Check("velocity_err_over_speed", met["vel_err"] / max(met["speed"], 1e-12), 0.0, 1e-4, "1", "abs"),
    ]
    return _report(
        "freefall",
        ndim,
        checks,
        {"n": snap["n"], **met, "drop": drop, "moved": moved, "pos_err": met["pos_err"]},
    )


# --------------------------------------------------------------------------- #
# 2. two-body contact
# --------------------------------------------------------------------------- #
def _pair_system(ndim, dt, radius, density, *, restitution, friction, k, vx, vy, gap, seed):
    v = np.zeros((2, ndim))
    v[0, 0] = vx
    v[1, 0] = 0.0
    if ndim > 1:
        v[0, 1] = vy
    pos = np.zeros((2, ndim))
    pos[0, 0] = -radius - gap
    pos[1, 0] = radius + gap
    pos[:, 1:] = 0.005
    system = _api.new_system(ndim=ndim, max_particles=2, dt=dt, seed=seed)
    _api.set_material(
        system,
        {
            "restitution": restitution,
            "friction": friction,
            "normalStiffness": k,
            "tangentialStiffness": 0.4 * k,
        },
    )
    _api.set_gravity(system, np.zeros(ndim))
    _api.set_domain(system, np.full(ndim, -0.01), np.full(ndim, 0.01))
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, pos, v, np.full(2, radius), density)
    return system


def _separate(system, radius, max_steps=40000, chunk=5):
    """Step until the pair has touched and separated again.

    Returns ``(snap, frames, contact_frames, separated)``.  ``frames`` is the
    full wall clock of the leg (approach + contact + drift); ``contact_frames``
    counts only the frames spent inside 1 % of touch, which is what the
    contact-window check is about.  Using ``frames`` there measured the drift
    after the collision, so the check failed on any pair whose post-contact
    separation took longer than ``20*t_contact`` (the 3D sphere drifts 1 % of
    ``2r`` in ~2e-4 s, i.e. 25x its 8e-6 s contact).
    """
    touched = False
    done = 0
    contact = 0
    while done < max_steps:
        _api.step(system, chunk)
        done += chunk
        snap = _api.snapshot(system)
        rel = snap["pos"][1] - snap["pos"][0]
        dist = float(np.linalg.norm(rel))
        separating = float(np.dot(snap["vel"][1] - snap["vel"][0], rel)) > 0.0
        if dist <= 2.0 * radius * (1.0 + 1e-6):
            contact += chunk
            touched = True
        if touched and dist > 2.0 * radius * 1.02 and separating:
            return snap, done, contact, True
    return _api.snapshot(system), done, contact, False


def _contact_period(ndim, radius, density, k):
    """Contact half-period of an equal pair at this dimension's mass scale."""
    m_single = particle_mass(ndim, radius, density)
    return contact_time(k, effective_mass(m_single, m_single))


def _pair_dt(ndim, dt, radius, density, k, frames=None):
    """Frame step that resolves a collision at this dimension's mass scale.

    A 3D sphere carries ``4r/3`` times the 2D disk mass, so its contact period is
    ``sqrt(4r/3) = 38.7x`` shorter at ``r = 0.5 mm``.  Running both dimensions at
    the 2D frame step leaves ~16 frames per 3D contact: ``e`` comes out 0.04 low,
    the turning point lags one frame and the normal impulse reads 10 % high (both
    measured).  Capping the frame step at ``t_contact/frames`` fixes it while
    leaving 2D untouched (its period is long enough that ``min`` keeps ``dt``).
    """
    frames = CONTACT_FRAMES if frames is None else frames
    t_contact = _contact_period(ndim, radius, density, k)
    return min(dt, t_contact / frames), t_contact


def gate_restitution(ndim=2, e=0.9, dt=5e-7, radius=5e-4, density=2500.0, v0=0.1, k=1e5, seed=11):
    """Two equal disks/spheres, one moving: measure ``e``, momentum and energy."""
    if not _begin():
        return _skip("restitution", ndim, "DEM not importable")
    dt, t_contact = _pair_dt(ndim, dt, radius, density, k)

    system = _pair_system(
        ndim, dt, radius, density, restitution=e, friction=0.0, k=k, vx=v0, vy=0.0, gap=2e-6, seed=seed
    )
    pre = _api.snapshot(system)
    post, steps, contact_frames, separated = _separate(system, radius)
    normal = np.zeros(ndim)
    normal[0] = 1.0
    met = restitution_metrics(pre["vel"], post["vel"], e=e, m1=1.0, m2=1.0, normal=normal)
    checks = [
        Check("n_particles", post["n"], 2, 0, "1", "abs"),
        Check("separated", 1.0 if separated else 0.0, 1.0, 0, "bool", "abs"),
        Check("e_measured", met["e_meas"], e, 0.02, "1", "abs"),
        Check("v1_post", met["v1_post"], met["v1_ref"], 0.02 * v0, "m/s", "abs"),
        Check("v2_post", met["v2_post"], met["v2_ref"], 0.02 * v0, "m/s", "abs"),
        Check("momentum_err", met["momentum_err"], 0.0, 1e-3, "1", "abs"),
        Check("energy_ratio", met["energy_ratio"], met["energy_ref"], 0.02, "1", "abs"),
        # Upper bound: a pair that never releases (stiction) shows up here.
        Check("contact_window", contact_frames * dt, t_contact, 20.0 * t_contact, "s", "bound"),
        # Lower bound: the sampled window must actually contain the contact, not a
        # single stray frame inside the 1 % band (measured ~1-2 t_contact).
        Check("contact_resolved", contact_frames * dt, 0.25 * t_contact, 0.0, "s", "min"),
    ]
    return _report(
        "restitution",
        ndim,
        checks,
        {"n": post["n"], "steps": steps, "contact_frames": contact_frames, **met, "t_contact": t_contact},
        note=f"e={e}",
    )


def _oblique_pair(ndim, dt, radius, density, mu, e, k, v_n, v_t, seed):
    return _pair_system(
        ndim, dt, radius, density, restitution=e, friction=mu, k=k, vx=v_n, vy=v_t, gap=2e-6, seed=seed
    )


def _normal_turn_snapshot(system, radius, axis=0, max_frames=40000):
    """Step one frame at a time and stop where the *initial normal* turns.

    The turning point is where the separation along ``axis`` stops shrinking.
    There the relative velocity along that axis is zero, so the normal impulse
    is exactly ``m_eff*v_n`` whatever the restitution is, and the tangential
    impulse can be read off as an impulse ratio.

    Two detectors look equivalent and are not. A velocity-sign test never fires
    for ``e = 0``: the normal dashpot is critical and the relative velocity
    approaches zero asymptotically instead of crossing it. A *radial* distance
    test fires early: the pair slides tangentially while it compresses, the
    centre line rotates, and the radial velocity turns before the normal one
    does — measured on this gate, 2.4 % of the normal impulse short. The axis
    the impulse was applied on is the well-defined one.
    """
    snap = _api.snapshot(system)
    sep_prev = float(snap["pos"][1][axis] - snap["pos"][0][axis])
    touched = False
    for frame in range(1, max_frames + 1):
        _api.step(system, 1)
        snap = _api.snapshot(system)
        sep = float(snap["pos"][1][axis] - snap["pos"][0][axis])
        touched = touched or sep < 2.0 * radius
        if touched and sep > sep_prev:
            return snap, frame, True
        sep_prev = sep
    return snap, max_frames, False


def _impulse_split(pre, peak, ndim, m_eff):
    """Split the contact impulse in the frame the contact actually used.

    The pair slides while it compresses, so the contact normal sweeps from the
    impact axis to the axis at the turning point; the impulse is applied along
    the *bisector* of the two. Decomposing along either end is a first-order
    error of opposite sign — on this gate the impact axis reads ``mu`` 6 % low
    and the turning axis 9 % high, while the bisector is within 2 % — so the
    bisector is used and the two ends are reported for the reader.
    """
    dv = peak["vel"] - pre["vel"]
    impulse = m_eff * (dv[1] - dv[0])
    sep = float(peak["pos"][1][0] - peak["pos"][0][0])
    if ndim > 1:
        sweep = float(peak["pos"][1][1] - peak["pos"][0][1]) / max(sep, 1e-30)
    else:
        sweep = 0.0
    half = 0.5 * sweep
    # n_hat is the impact axis rotated by half the sweep, pointing 1 <- 0.
    norm = np.sqrt(1.0 + half * half)
    n_hat = np.array([1.0, half]) / norm
    if ndim == 1:
        j_n = abs(float(impulse[0]))
        j_t = 0.0
    else:
        j_n = abs(float(np.dot(impulse[:2], n_hat)))
        j_t = abs(float(impulse[0] * n_hat[1] - impulse[1] * n_hat[0]))
    raw_j_n = abs(float(impulse[0]))
    raw_j_t = abs(float(impulse[1])) if ndim > 1 else 0.0
    return {"j_n": j_n, "j_t": j_t, "raw_j_n": raw_j_n, "raw_j_t": raw_j_t, "sweep": sweep}


def gate_coulomb(ndim=2, dt=5e-7, radius=5e-4, density=2500.0, v_n=0.5, v_t=0.5,
                 mu=0.4, k=1e5, seed=13):
    """Sliding oblique impact: ``|J_t| / |J_n|`` must equal ``mu`` at compression.

    ``restitution=0`` is not a physics choice: the measurement stops at the
    turning point of the impact axis, where the normal impulse absorbed is
    ``m_eff*v_n`` for every ``e``, so a fully dissipative normal law keeps the
    gate free of a rebound model. ``v_t`` stays above the cap ``mu*v_n/2`` so
    the contact slides through the whole compression phase and the ratio is the
    friction coefficient rather than a stiction transient.
    """
    if not _begin():
        return _skip("coulomb", ndim, "DEM not importable")
    dt, _t_contact = _pair_dt(ndim, dt, radius, density, k)
    system = _oblique_pair(ndim, dt, radius, density, mu, 0.0, k, v_n, v_t, seed)
    pre = _api.snapshot(system)
    peak, frames, compressed = _normal_turn_snapshot(system, radius)
    m_single = particle_mass(ndim, radius, density)
    m_eff = effective_mass(m_single, m_single)
    pair = 2.0 * m_eff
    split = _impulse_split(pre, peak, ndim, m_eff)
    j_n = split["j_n"]
    j_t = split["j_t"]
    ratio = j_t / max(j_n, 1e-30)
    cap = coulomb_metrics(j_t, mu, 0.0, abs(v_n))
    checks = [
        Check("n_particles", peak["n"], 2, 0, "1", "abs"),
        Check("compressed", 1.0 if compressed else 0.0, 1.0, 0, "bool", "abs"),
        Check("normal_impulse", j_n / pair, 0.5 * abs(v_n), 0.06 * 0.5 * abs(v_n), "m/s", "abs"),
        Check("friction_ratio", ratio, mu, 0.08 * mu, "1", "abs"),
        Check("slip_vs_cap", j_t / pair, cap["cap"], 0.10 * cap["cap"], "m/s", "abs"),
        Check("sliding_reachable", 0.5 * abs(v_t), cap["cap"], 0, "m/s", "min"),
    ]
    return _report(
        "coulomb",
        ndim,
        checks,
        {"n": peak["n"], "frames": frames, "j_n": j_n, "j_t": j_t, "cap_velocity": cap["cap"],
         "raw_ratio": split["raw_j_t"] / max(split["raw_j_n"], 1e-30), "sweep": split["sweep"],
         "mu": mu, "v_n": v_n, "v_t": v_t},
    )


def gate_coulomb_frictionless(ndim=2, dt=5e-7, radius=5e-4, density=2500.0, v_n=0.5,
                              v_t=0.5, k=1e5, seed=17):
    """``mu = 0`` control: the impact must carry no tangential impulse.

    The tolerance has two named parts, ``|dv_t| <= SLIP_FLOOR + allowance``:

    * ``SLIP_FLOOR = 1e-4 m/s`` is the instrument floor — the velocity snapshot
      is f32, so a tangential change below this is not resolvable.
    * ``v_n*v_t*t_contact/(2R)`` is geometric: with no friction the pair still
      slides during the contact, so the impulse keeps following the rotating
      centre line and shows up on the tangential axis as ``v_n*sin(theta)`` with
      ``theta ~ v_t*t_contact/(2R)``. That is a rotation of the normal, not a
      friction force, so it is allowed for explicitly — the same impact with
      ``mu = 0.4`` measures ~18x this allowance.
    """
    if not _begin():
        return _skip("coulomb-mu0", ndim, "DEM not importable")
    dt, _t_contact = _pair_dt(ndim, dt, radius, density, k)
    system = _oblique_pair(ndim, dt, radius, density, 0.0, 0.0, k, v_n, v_t, seed)
    pre = _api.snapshot(system)
    peak, frames, compressed = _normal_turn_snapshot(system, radius)
    m_single = particle_mass(ndim, radius, density)
    m_eff = effective_mass(m_single, m_single)
    pair = 2.0 * m_eff
    split = _impulse_split(pre, peak, ndim, m_eff)
    dv_t = split["j_t"] / pair
    t_contact = contact_time(k, m_eff)
    geometric = abs(v_n) * abs(v_t) * t_contact / (2.0 * radius)
    allowance = SLIP_FLOOR + geometric
    checks = [
        Check("n_particles", peak["n"], 2, 0, "1", "abs"),
        Check("compressed", 1.0 if compressed else 0.0, 1.0, 0, "bool", "abs"),
        Check("slip_abs", dv_t, 0.0, allowance, "m/s", "abs"),
        Check("normal_impulse", split["j_n"] / pair, 0.5 * abs(v_n),
              0.06 * 0.5 * abs(v_n), "m/s", "abs"),
    ]
    return _report(
        "coulomb-mu0",
        ndim,
        checks,
        {"n": peak["n"], "frames": frames, "dv_t": dv_t, "allowance": allowance,
         "slip_floor": SLIP_FLOOR, "geometric_allowance": geometric,
         "t_contact": t_contact, "sweep": split["sweep"]},
    )


# --------------------------------------------------------------------------- #
# 3. wall projection
# --------------------------------------------------------------------------- #
def gate_wall(ndim=2, dt=1e-6, radius=5e-4, density=2500.0, speed=2.0, steps=4000, seed=19):
    """A fast particle must be stopped by projection, not pass through the floor."""
    if not _begin():
        return _skip("wall", ndim, "DEM not importable")
    gravity = np.zeros(ndim)
    gravity[1] = -9.81
    pos = np.zeros((1, ndim))
    pos[0, 1] = 1.5 * radius
    pos[0, 0] = 0.005
    vel = np.zeros((1, ndim))
    vel[0, 1] = -speed
    system = _api.new_system(ndim=ndim, max_particles=1, dt=dt, seed=seed)
    _api.set_material(system, {"restitution": 0.0, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, gravity)
    _api.set_domain(system, np.zeros(ndim), np.full(ndim, 0.01))
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, pos, vel, np.full(1, radius), density)
    _advance(system, steps, chunk=100)
    snap = _api.snapshot(system)
    wall = wall_penetration(snap["pos"], snap["radius"], axis=1, limit=0.05)
    rest = abs(float(snap["pos"][0, 1]) - radius) / radius
    checks = [
        Check("n_particles", snap["n"], 1, 0, "1", "abs"),
        Check("rel_penetration", wall["rel_penetration"], 0.05, 0, "1", "bound"),
        Check("rest_offset", rest, 0.0, 0.05, "1", "abs"),
        Check("normal_velocity_after", abs(float(snap["vel"][0, 1])), 0.0, 0.01 * speed, "m/s", "abs"),
    ]
    return _report("wall", ndim, checks, {"n": snap["n"], **wall, "rest_offset": rest})


# --------------------------------------------------------------------------- #
# 4. packing porosity vs friction
# --------------------------------------------------------------------------- #
def _lattice_places(ndim, count, lo, hi, radius_min, radius_max, seed):
    """Deterministic loose lattice of ``count`` particles resting on the floor.

    A lattice (with a horizontal jitter well below the collision slack)
    guarantees no initial overlap, so the measured porosity is a relaxation
    result and not an artefact of a bad insertion. Gravity acts along the last
    axis, as declared by the case files (2D: y, 3D: z). The cloud starts one
    particle diameter per layer above the floor, which keeps the free-fall gap
    out of the relaxation budget.
    """
    rng = np.random.default_rng(seed)
    g = ndim - 1
    spacing = 2.0 * radius_max * 1.02
    horiz = [axis for axis in range(ndim) if axis != g]
    counts = [max(1, int((hi[axis] - lo[axis] - 2.0 * radius_max) // spacing)) for axis in horiz]
    per_layer = int(np.prod(counts))
    layers = int(np.ceil(count / per_layer))
    order = np.arange(per_layer * layers)
    rng.shuffle(order)
    chosen = order[:count]
    pos = np.zeros((count, ndim))
    for slot, flat in enumerate(chosen):
        layer, rem = divmod(int(flat), per_layer)
        pos[slot, g] = lo[g] + radius_max + (layer + 0.5) * spacing
        for axis, size in zip(horiz, counts):
            rem, cell = divmod(rem, size)
            pos[slot, axis] = lo[axis] + radius_max + (cell + 0.5) * spacing
    radius = rng.uniform(radius_min, radius_max, count)
    jitter = rng.uniform(-0.005, 0.005, (count, ndim)) * spacing
    jitter[:, g] = 0.0
    pos = pos + jitter
    pos[:, g] += lo[g] - float(np.min(pos[:, g] - radius))
    return pos, radius


def _packing_run(geom, mu, max_steps, seed_shift=0):
    dt = geom["dt"]
    lo = np.asarray(geom["domain"]["min"], dtype=np.float64)
    hi = np.asarray(geom["domain"]["max"], dtype=np.float64)
    gravity = np.zeros(geom["ndim"])
    gravity[-1] = -9.81
    pos, radius = _lattice_places(
        geom["ndim"], geom["count"], lo, hi, geom["radius_min"], geom["radius_max"], geom["seed"] + seed_shift
    )
    system = _api.new_system(
        ndim=geom["ndim"], max_particles=geom["count"], dt=dt, seed=geom["seed"] + seed_shift
    )
    material = dict(geom["material"])
    material["friction"] = float(mu)
    material["rollingFriction"] = 0.0
    _api.set_material(system, material)
    _api.set_gravity(system, gravity)
    _api.set_domain(system, lo, hi)
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, pos, np.zeros_like(pos), radius, geom["density"])
    snap = _api.snapshot(system)
    chunk = max(50, int(0.002 / dt))
    done = 0
    settled = False
    ratios = []
    while done < max_steps:
        _api.step(system, chunk)
        done += chunk
        snap = _api.snapshot(system)
        state = settle_metrics(
            snap["vel"], radius_min=geom["radius_min"], gravity=9.81, factor=SETTLE_FACTOR
        )
        ratios.append(state["ratio"])
        if len(ratios) >= 3 and all(ratio <= state["threshold"] for ratio in ratios[-3:]):
            settled = True
            break
    base = float(np.prod(hi[: geom["ndim"] - 1] - lo[: geom["ndim"] - 1]))
    met = packing_metrics(snap["radius"], snap["pos"], geom["ndim"], base)
    met.update(
        {
            "steps": done,
            "settled": 1.0 if settled else 0.0,
            "ratio": ratios[-1] if ratios else float("nan"),
            "mu": float(mu),
            "n": snap["n"],
        }
    )
    return met


def gate_packing(key="dem_2d_packing", mus=None, max_steps=None):
    """Bed porosity must increase monotonically with inter-particle friction."""
    from tests.dem import _cases

    if not _begin():
        return _skip("packing", 0, "DEM not importable")
    item = _cases.entry(key)
    geom = _cases.geometry(key)
    mus = tuple(mus or item.get("mus") or (0.0, 0.25, 0.5))
    steps = int(max_steps or item.get("maxSteps", 8000))
    # Every leg starts from the same packing (``seed_shift=0``): the comparison
    # is between friction values, so the initial state must not vary with the
    # leg index.  With per-leg shifts the one-sigma porosity spread of the
    # initial lattice (~0.005) is the same size as the trend being asserted.
    runs = [_packing_run(geom, mu, max_steps=steps) for mu in mus]
    eps = [run["epsilon"] for run in runs]
    diffs = [eps[i + 1] - eps[i] for i in range(len(eps) - 1)]
    friction_runs = [run for run in runs if run["mu"] > 0.0]
    if not friction_runs:
        raise ValueError(
            f"packing gate needs at least one mu>0 leg, got mus={list(mus)}: a "
            "frictionless bed cannot come to rest, so a mu=0-only sweep would "
            "assert nothing"
        )
    overlaps = [run["max_pair_overlap_rel"] for run in runs]
    checks = [
        Check("n_particles", runs[0]["n"], geom["count"], 0, "1", "abs"),
        # A frictionless bed keeps creeping by construction (no tangential
        # dissipation): the mu=0 leg runs to the step cap with a steady v_rms
        # (measured: 2D 12000 steps, ratio 0.203 of the 5e-2 bound; 3D 14000
        # steps, 0.0498 -- one sample under the bound but never three in a row).
        # The registered V3.4 criteria are porosity and overlap; "at rest" is
        # asserted on the legs that physically can rest, i.e. every mu>0 leg, and
        # the mu=0 leg is judged by porosity only. Both counts are printed
        # (``settled_legs`` over all legs, ``settled_friction_legs`` over mu>0).
        Check(
            "settled_friction_legs",
            float(sum(1 for run in friction_runs if run["settled"])),
            float(len(friction_runs)),
            0,
            "1",
            "min",
        ),
        # Registered V3.4: the soft-contact overlap of a settled bed must stay
        # below 2 % of the touching distance (delta ~ F/k for a linear spring;
        # measured 2D 2.39e-3, 3D 2.60e-4 relative, i.e. 8x / 77x below the bound).
        Check("max_overlap_rel", max(overlaps), 0.02, 0, "1", "bound"),
        Check("eps_high_minus_low", eps[-1] - eps[0], 0.005, 0, "1", "min"),
    ]
    checks += [Check(f"diff_{i}", diff, -0.003, 0, "1", "min") for i, diff in enumerate(diffs)]
    return _report(
        "packing",
        geom["ndim"],
        checks,
        {
            "n": runs[0]["n"],
            "epsilon": eps,
            "diffs": diffs,
            "mus": list(mus),
            "steps": [run["steps"] for run in runs],
            "tops": [run["top"] for run in runs],
            "settled": [bool(run["settled"]) for run in runs],
            "settled_legs": float(sum(1 for run in runs if run["settled"])),
            "settled_friction_legs": float(
                sum(1 for run in friction_runs if run["settled"])
            ),
            "ratios": [run.get("ratio", float("nan")) for run in runs],
            "max_overlap_rel": overlaps,
            "max_pair_overlap": [run["max_pair_overlap"] for run in runs],
        },
        note=f"case={key} max_steps={steps}",
    )


# --------------------------------------------------------------------------- #
# 5. two-way momentum ledger
# --------------------------------------------------------------------------- #
def _fluid_momentum(v_lu, rho_ref, dx, dt, ndim):
    """Physical fluid momentum of the periodic box, per unit depth in 2D."""
    # ``lb.v`` is a (nx, ny, nz, 3) field, so flatten every spatial axis instead
    # of assuming a 2D shape.
    comp = np.asarray(v_lu, dtype=np.float64)[..., :ndim].reshape(-1, ndim)
    # float64 accumulation on purpose: ``v`` is an f32 field, and numpy sums an
    # f32 array in f32, which puts ~1e-11 kg*m/s of noise straight into the
    # ledger residual (the signal here is 1e-11).
    total = np.sum(comp, axis=0)
    return rho_ref * (dx ** ndim) * total * dx / dt, int(comp.shape[0])


def gate_coupling(nx=16, ny=16, dx=2.5e-4, dt=1e-4, n_particles=4, radius=5e-4, density=2500.0,
                  fluid_density=1.2, fluid_viscosity=1.8e-5, u_fluid=0.0, v_particle=0.1,
                  steps=100, mode="two-way", seed=23, settle=20):
    """Newton's third law across the DEM/LBM boundary on a periodic box.

    The fluid starts **at rest** and the particles are dragged through it.  That
    is not cosmetic: a uniform background flow makes the fluid side a difference
    of two large f32 fields -- 4096 cells at ``u_lu = 0.01`` carry round-off
    structure of ``~10 ulp`` each, which random-walks to 1e-9 in the ledger
    (measured: 4 % residual at both 200 and 5000 frames, with the per-frame
    exchange itself correct to 0.2 %).  With a still fluid the momentum *is* the
    signal.

    Geometry is sized around two hard f32 limits that the earlier 64x64, dt=1e-6
    fixture sat on the wrong side of:

    * **Force slot.**  The LBM source lands as ``3*w*F_lu`` on distributions of
      order 0.1, so a cell increment below ``eps(0.1) = 7.5e-9`` is rounded away
      and the fluid does not move at all (measured: a 7.3e-9 slot leaves
      ``dp_fluid`` bit-identical to the no-source control).  Here the per-cell
      slot is ``2.9e-8``.
    * **Signal-to-noise.**  The ledger divides a 1e-9 momentum by a field whose
      round-off is also 1e-9 at 64x64.  On an 16x16 box with ``dt = 1e-4`` the
      per-frame increment is ``1.65e-11`` against ``~2e-13`` of accumulation
      noise, i.e. residual ~1e-4 (measured per-frame: ``dp_fluid`` equals the
      booked impulse to all printed digits).

    The particles sit on a 2x2 lattice one third of the box apart, so no pair is
    within a diameter: contact impulses would enter ``dp_particle`` and the fluid
    would never see them (measured: 39 % area fraction from random placement put
    ``dp_particle`` at 5.6e-3 while the fluid took 1e-9).

    The particles must also stay inside the box.  A particle that leaves the
    domain keeps its momentum but the velocity snapshot zeroes it, which showed
    up as a spurious ``dp_particle = -2.7e-3``; 100 frames of ``0.1 m/s`` travel
    0.5 mm of the 4 mm box.
    """
    if not _begin():
        return _skip("coupling", 2, "DEM not importable")
    lb = _api.lbm2d(nx=nx, ny=ny, dx=dx, dt=dt)
    _api.prime_uniform_flow(lb, np.array([u_fluid * dt / dx, 0.0, 0.0]))

    lo = np.zeros(2)
    hi = np.array([nx * dx, ny * dx])
    cols = int(np.ceil(np.sqrt(n_particles)))
    spacing = hi[0] / (cols + 1.0)
    if spacing <= 2.0 * radius * 1.05:
        raise ValueError(
            f"gate_coupling lattice spacing {spacing:.3e} m is not above one diameter "
            f"({2.0 * radius:.3e} m): contacts would pollute dp_particle"
        )
    pos = np.empty((n_particles, 2))
    for k in range(n_particles):
        pos[k, 0] = spacing * (1 + k % cols)
        pos[k, 1] = spacing * (1 + k // cols)
    vel = np.zeros((n_particles, 2))
    vel[:, 0] = v_particle
    system = _api.new_system(ndim=2, max_particles=n_particles, dt=dt, dx=dx, seed=seed)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, np.zeros(2))
    _api.set_domain(system, lo, hi)
    # No solid walls in the momentum ledger gate: a projection or reflection puts
    # a momentum change on the particles that the fluid never sees, so the ledger
    # can never close.
    _api.set_wall_bc(system, "none")
    _api.add_particles(system, pos, vel, np.full(n_particles, radius), density)
    # The coupler must attach before the first ``lb.step``: the force hook is
    # compiled into the LBM step kernel (its constructor raises otherwise).
    coupler = _api.lbm_coupler(lb, mode=mode, fluid_density=fluid_density, fluid_viscosity=fluid_viscosity)
    _api.set_coupler(system, coupler)
    # Same priming transient as the control leg: decay it before the ledger opens.
    for _ in range(settle):
        _api.fluid_step(lb)
    p_before, cells = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    pre = _api.snapshot(system)
    booked_before = float(lb.dem.impulse[None])
    for _ in range(steps):
        _api.fluid_step(lb)
        _api.step(system, 1)
    # The coupler books a frame's impulse into ``momentum_src`` *after* the fluid
    # step that consumed the previous one, so the last frame is still in flight.
    # One more fluid step books it; without it the ledger drops 1/steps of the
    # exchange.
    _api.fluid_step(lb)
    post = _api.snapshot(system)
    p_after, _ = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    booked = float(lb.dem.impulse[None]) - booked_before
    mass = np.asarray(pre.get("mass", np.zeros(0)), dtype=np.float64).reshape(-1)
    dvel = np.asarray(post["vel"] - pre["vel"], dtype=np.float64)
    dvel = dvel.reshape(mass.size, -1)[:, :2] if mass.size else np.zeros((0, 2))
    dp_particle = np.sum(mass[:, None] * dvel, axis=0) if np.any(mass) else np.zeros(2)
    dp_fluid = p_after - p_before
    floor = 1e-14
    def pad(vec):
        array = np.asarray(vec, dtype=np.float64)
        return np.concatenate([array, np.zeros(3 - array.size)])

    met = momentum_ledger_metrics(pad(dp_particle), pad(dp_fluid), floor=floor)
    exchange = float(np.max(np.abs(dp_particle)))
    # DEM-side invariant, independent of the fluid: what the coupler booked must
    # be what the particles actually handed over.
    booked_residual = abs(booked - exchange) / exchange if exchange > 0.0 else 0.0
    checks = [
        Check("n_particles", post["n"], n_particles, 0, "1", "abs"),
        Check("cells", cells, nx * ny, 0, "1", "abs"),
        Check("two_way_exchange", exchange, 1e-10, 0, "kg*m/s", "min"),
        Check("booked_residual", booked_residual, 0.0, 1e-6, "1", "abs"),
        Check("ledger_residual", met["rel"], 0.0, 2e-3, "1", "abs"),
    ]
    return _report(
        "coupling",
        2,
        checks,
        {"n": post["n"], "dp_particle": dp_particle.tolist(), "dp_fluid": dp_fluid.tolist(),
         "booked_impulse": booked, **met},
    )


def gate_coupling_control(nx=40, ny=40, dx=1e-4, dt=1e-6, fluid_density=1.2, u_fluid=0.1, steps=200,
                          settle=100):
    """Control leg: the periodic box with no particles must keep its momentum.

    Deliberately DEM-free: this leg judges the LBM side of the ledger alone, so
    it stays live even while the granular package is still being written.  It is
    not Taichi-free though: ``_api.lbm2d`` creates fields, so this leg calls
    :func:`ensure_taichi` itself instead of :func:`_begin` -- under ``--isolate``
    it is the first thing to run in a fresh process, and without the call it died
    with ``TaichiRuntimeError: Cannont create field, maybe you forgot to call
    ti.init() first`` from the LBM constructor.
    """
    ensure_taichi()
    lb = _api.lbm2d(nx=nx, ny=ny, dx=dx, dt=dt)
    _api.prime_uniform_flow(lb, np.array([u_fluid * dt / dx, 0.0, 0.0]))
    # Priming writes the macro state directly, so the first frames relax towards
    # the uniform field.  That transient is not a momentum source and used to be
    # booked as one: it measured 1.1e-11 kg*m/s, ~2.6x the drag signal of the
    # particle leg, i.e. it alone forced a 0.84 residual.  Let it decay first.
    for _ in range(settle):
        _api.fluid_step(lb)
    p0, _ = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    for _ in range(steps):
        _api.fluid_step(lb)
    p1, _ = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    seed = float(np.max(np.abs(p0)))
    rel = float(np.max(np.abs(p1 - p0))) / max(seed, 1e-30)
    checks = [
        Check("seeded_flow", seed, 0.0, 0.0, "kg*m/s", "min"),
        Check("momentum_drift", rel, 0.0, 1e-3, "1", "abs"),
    ]
    return _report(
        "coupling-control",
        2,
        checks,
        {"p0": p0.tolist(), "p1": p1.tolist(), "rel": rel, "settle": settle},
    )


def gate_null_coupler(ndim=2, dt=1e-5, steps=3000, seed=37):
    """With a null coupler the DEM trajectory must stay the analytic free fall."""
    if not _begin():
        return _skip("null-coupler", ndim, "DEM not importable")
    report = gate_freefall(ndim=ndim, dt=dt, steps=steps, seed=seed, coupler=_api.null_coupler())
    if report["status"] == "SKIP":
        return report
    report["gate"] = "null-coupler"
    return report


def gate_one_way_non_reacting(
    nx=32, ny=32, dx=1e-4, dt=1e-6, n_particles=4, radius=2e-4, density=2500.0,
    fluid_density=1.2, fluid_viscosity=1.8e-5, u_fluid=0.1, steps=400, seed=41,
):
    """One-way coupling moves particles without pushing back on the flow."""
    if not _begin():
        return _skip("one-way", 2, "DEM not importable")
    lb = _api.lbm2d(nx=nx, ny=ny, dx=dx, dt=dt)
    _api.prime_uniform_flow(lb, np.array([u_fluid * dt / dx, 0.0, 0.0]))
    p0, _ = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    lo = np.zeros(2)
    hi = np.array([nx * dx, ny * dx])
    rng = np.random.default_rng(seed)
    pos = lo + radius + rng.uniform(size=(n_particles, 2)) * (hi - lo - 2 * radius)
    system = _api.new_system(ndim=2, max_particles=n_particles, dt=dt, dx=dx, seed=seed)
    _api.set_material(system, {"restitution": 0.9, "friction": 0.3, "normalStiffness": 1e4})
    _api.set_gravity(system, np.zeros(2))
    _api.set_domain(system, lo, hi)
    _api.set_wall_bc(system, "project")
    _api.add_particles(system, pos, np.zeros_like(pos), np.full(n_particles, radius), density)
    _api.set_coupler(
        system,
        _api.lbm_coupler(lb, mode="one-way", fluid_density=fluid_density, fluid_viscosity=fluid_viscosity),
    )
    pre = _api.snapshot(system)
    for _ in range(steps):
        _api.fluid_step(lb)
        _api.step(system, 1)
    post = _api.snapshot(system)
    p1, _ = _fluid_momentum(_api.fluid_velocity(lb), fluid_density, dx, dt, 2)
    seed = float(np.max(np.abs(p0)))
    drift = float(np.max(np.abs(p1 - p0))) / max(seed, 1e-30)
    moved = float(np.max(np.linalg.norm(post["pos"] - pre["pos"], axis=1)))
    checks = [
        Check("n_particles", post["n"], n_particles, 0, "1", "abs"),
        Check("fluid_momentum_drift", drift, 0.0, 1e-3, "1", "abs"),
    ]
    return _report("one-way", 2, checks, {"n": post["n"], "moved": moved, "drift": drift, "p0": p0.tolist()})


# --------------------------------------------------------------------------- #
# 6. checkpoint
# --------------------------------------------------------------------------- #
def gate_checkpoint(ndim=2, dt=1e-5, seed=29, tmpdir=None):
    """Save/load must reproduce the particle state and keep integrating."""
    if not _begin():
        return _skip("checkpoint", ndim, "DEM not importable")
    system = _api.new_system(ndim=ndim, max_particles=3, dt=dt, seed=seed)
    _api.set_material(system, {"restitution": 0.4, "friction": 0.2, "normalStiffness": 1e4})
    gravity = np.zeros(ndim)
    gravity[1] = -9.81
    _api.set_gravity(system, gravity)
    _api.set_domain(system, np.zeros(ndim), np.full(ndim, 0.01))
    pos = np.full((3, ndim), 0.004)
    pos[:, 0] += np.array([-0.001, 0.0, 0.001])
    vel = np.zeros((3, ndim))
    vel[:, 0] = (0.1, -0.05, 0.02)
    _api.add_particles(system, pos, vel, np.full(3, 3e-4), 2500.0)
    _advance(system, 60)
    if not _api.has_checkpoint(system):
        return _skip("checkpoint", ndim, "DEMSystem exposes no checkpoint entry (save/load)")
    root = Path(tmpdir) if tmpdir is not None else Path(tempfile.mkdtemp(prefix="dem_ckpt_"))
    path = root / "state.bin"
    if not _api.save_state(system, path):
        return _skip("checkpoint", ndim, "no checkpoint writer found")
    snap_a = _api.snapshot(system)
    _advance(system, 120)
    snap_b = _api.snapshot(system)
    fresh = _api.new_system(ndim=ndim, max_particles=3, dt=dt, seed=seed)
    _api.set_material(fresh, {"restitution": 0.4, "friction": 0.2, "normalStiffness": 1e4})
    _api.set_gravity(fresh, gravity)
    _api.set_domain(fresh, np.zeros(ndim), np.full(ndim, 0.01))
    _api.load_state(fresh, path)
    snap_r = _api.snapshot(fresh)
    pos_err = float(np.max(np.abs(snap_r["pos"] - snap_a["pos"])))
    vel_err = float(np.max(np.abs(snap_r["vel"] - snap_a["vel"])))
    checks = [
        Check("n_particles", snap_r["n"], 3, 0, "1", "abs"),
        Check("advance_before_save", float(np.max(np.abs(snap_b["pos"] - snap_a["pos"]))), 1e-6, 0, "m", "min"),
        Check("pos_roundtrip", pos_err, 0.0, 1e-9, "m", "abs"),
        Check("vel_roundtrip", vel_err, 0.0, 1e-9, "m/s", "abs"),
    ]
    return _report("checkpoint", ndim, checks, {"n": snap_r["n"], "pos_err": pos_err, "vel_err": vel_err})


# --------------------------------------------------------------------------- #
# 7. decoupling
# --------------------------------------------------------------------------- #
def gate_decoupling(root=None):
    """Static AST gate: the DEM core must not import the solver."""
    from tests.dem import decoupling

    _api.ADAPTATIONS.clear()
    ok, rows = decoupling.self_check()
    checks = [Check("scanner_teeth", 1.0 if ok else 0.0, 1.0, 0, "bool", "min")]
    report = decoupling.scan_package(root=root)
    if report["state"] == "skip":
        if not ok:
            raise AssertionError(f"NO TEETH: synthetic self-check failed: {rows}")
        return _skip("decoupling", 0, report.get("reason", "DEM absent"))
    checks.append(Check("files_read", report["files_read"], 3.0, 0, "files", "min"))
    checks.append(Check("violations", float(len(report["violations"])), 0.0, 0, "hits", "abs"))
    return _report(
        "decoupling",
        0,
        checks,
        {"n": report["files_read"], "files_read": report["files_read"], "violations": len(report["violations"])},
        note=f"core={report['core_scanned']} bridge_refs={len(report['bridge_violations'])}",
    )


# --------------------------------------------------------------------------- #
# 0. harness self-tests
# --------------------------------------------------------------------------- #
def gate_harness(min_rows=10):
    """The harness must reject wrong data before its verdicts are trusted."""
    from tests.dem import _selftest

    _api.ADAPTATIONS.clear()
    rows = _selftest.run()
    checks = [Check(row["name"], 1.0 if row["ok"] else 0.0, 1.0, 0.0, "bool", "min") for row in rows]
    checks.append(Check("rows", float(len(rows)), float(min_rows), 0.0, "count", "min"))
    metrics = {"n": len(rows), "failed": [row["name"] for row in rows if not row["ok"]]}
    return _report("harness", 0, checks, metrics, note="oracle/metric/static self-tests")

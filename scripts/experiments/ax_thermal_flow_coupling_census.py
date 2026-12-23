# -*- coding: utf-8 -*-
"""Structural + measured census of the temperature -> flow coupling.

Role: decides, per solver format, whether the FLOW path can see the THERMAL
field at all, and which channel carries it.  Two independent halves:

Callers: manual diagnosis (``census`` / ``jit``); the paired gate
``tests/misc/test_ax_thermal_flow_coupling_census.py`` runs ``census`` with
tampering probes.  ``jit`` needs Taichi and is a judgement bench, not a test.

``census``  -- AST only, zero Taichi, zero field allocation.  For each format it
    lists every read of a thermal field (TF/TS/get_TF/temperature) or of the
    ``eos`` flag that happens *inside a flow-path function*, classified by role:
    viscosity_from_T / drag_from_T / density_from_T / buoyancy_from_T /
    mass_source_from_T / eos_in_flow.  A role with no hit is reported DEAD, not
    "not found" -- the pattern set is proven against 2D's live Sutherland branch
    (``--self-test``), so DEAD means the patterns cannot miss it.

``jit``     -- measured proof on a prescribed-temperature fixture.  The thermal
    stepping is frozen (TF_delay/TS_delay out of reach) so the two legs differ
    ONLY in the temperature field the flow could read; after N steps the flow
    fields are compared bit-wise.  Legs:
      null          : T = 305 K uniform vs 900 K uniform  -> expect identical
      gradient      + radial T ramp vs uniform             -> expect identical
      eos           : COMPRESSIBLE vs INCOMPRESSIBLE          -> expect identical
      active        : pyro TCalib armed + drho != 0        -> expect DIFFERENT
                      (this is the harness's tooth: it must be able to see the
                      one live channel, otherwise the null legs are meaningless)

Why: AGENTS records  that ``eos`` is inert across the whole AB-strict
chain, and  that the pellet's burnout-phase temperature sits 40-80 K
under the furnace.  This instrument says which channels exist today so the fix
order is set by structure + measurement rather than by narrative.
"""

from __future__ import annotations

import argparse
import ast
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SRC = os.path.join(ROOT, "src", "LBM")

# Flow-path functions per format.  Anything that can decide mu, rho, u, beta, or
# the body force belongs here; scalar-source / radiation / chemistry bodies do
# not (they are downstream of the flow, not inputs to it).
FLOW_FN_MARKERS = (
    "viscosity", "kinetic_viscosity", "tau", "_tau", "_geq", "geq", "_source",
    "_acceleration", "_acceleration_at_velocity", "_macro_local", "_ext_acc",
    "darcy_force", "inject", "_collide", "mrt_collide", "ab_step_fluid",
    "_step_ab", "aa_step", "slbm", "equilibrium", "macro", "step_flow",
    "_fp_", "collision", "_porosity", "limit_velocity", "_mu_lu",
)

# A *value* read of the thermal field.  Deliberately excludes the boolean switch
# ``self.temperature`` and the ``*_delay`` gates: those say "a thermal step exists",
# not "the flow read a temperature".  Counting them is how a census lies.
T_VALUE_READS = ("TF_S", "TS_S", "get_TF", "get_TS", "TF_phys", "TS_phys",
                 "T_phys", "TF_v_ref", "TF_v_scale", "TS_v_ref", "TS_v_scale",
                 "T_local", "temperature_field")
STATE_READS = ("eos", "FLUID_STATE_EQUATION", "COMPRESSIBLE", "INCOMPRESSIBLE",
               "vanderwaals")
GRAVITY_READS = ("gravity", "g_vec", "buoyancy", "boussinesq", "boussinesq")

# role -> (function-name markers, read-name tuple)
ROLES = {
    "viscosity/tau from T": (("viscosity", "tau", "collide", "mrt", "geq",
                              "equilibrium", "collision", "_mu_lu"), T_VALUE_READS),
    "Darcy drag from T": (("acceleration", "darcy", "porosity", "fp_"), T_VALUE_READS),
    "density/EOS flag read in flow": (FLOW_FN_MARKERS, STATE_READS),
    "pyro gas source from T": (("inject", "pyro", "macro", "source"), T_VALUE_READS),
    "buoyancy rho(T)*g": (("acceleration", "ext_acc", "geq", "source"), GRAVITY_READS),
}

FORMATS = {
    "ax": ["LBM_ax/_flow.py", "LBM_ax/_collision.py", "LBM_ax/_evolution.py",
           "LBM_ax/_core.py", "LBM_ax/_io.py", "LBM_ax/_slbm.py"],
    "2D": ["LBM2D/_flow.py", "LBM2D/_collision.py", "LBM2D/_evolution.py",
           "LBM2D/_core.py", "LBM2D/_step_sources.py", "LBM2D/_boundary.py"],
    "3D": ["LBM3D/_evolution.py", "LBM3D/_core.py", "LBM3D/_initialize.py",
           "LBM3D/_boundary.py", "LBM3D/_slbm.py"],
}


def _is_flow_function(name: str) -> bool:
    n = name.lower()
    return any(m in n for m in FLOW_FN_MARKERS)


def _loads(node):
    """Yield (lineno, identifier) for every name/attribute read in a subtree."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            yield sub.lineno, sub.attr
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            yield sub.lineno, sub.id


def _matched(line, ident, keys):
    for key in keys:
        # exact / prefix / underscore-padded: catches TF_S and _pyro_tcalib_ref's
        # T_local but not 'counts' matching 'TS'.
        if ident == key or ident.startswith(key) or f"_{key}_" in f"_{ident}_":
            return key
    return None


def _is_taichi(fn) -> bool:
    """Only decorated kernel/func bodies: what actually runs on the device.

    Without this filter the census counts Python-side setters and field
    declarations in _core.py/_io.py as "reads in the flow path", which inflates a
    LIVE cell into noise -- and a noisy LIVE cell is as useless as a false DEAD.
    """
    for dec in fn.decorator_list:
        name = ""
        if isinstance(dec, ast.Attribute):
            name = dec.attr
        elif isinstance(dec, ast.Name):
            name = dec.id
        elif isinstance(dec, ast.Call):
            name = getattr(dec.func, "attr", getattr(dec.func, "id", ""))
        if name in ("kernel", "func"):
            return True
    return False


def scan_format(files, base=None) -> dict:
    """Every thermal-value / EOS / gravity read that happens inside a flow function.

    ``base`` overrides SRC so a gate can point the scanner at a tampered copy of
    the tree -- a census whose verdict cannot be flipped by editing the source is
    decoration, not a measurement.
    """
    root = base or SRC
    hits = []
    missing = []
    for rel in files:
        path = os.path.join(root, rel)
        if not os.path.exists(path):
            missing.append(rel)
            continue
        with open(path, "r", encoding="utf-8") as fh:
            tree = ast.parse(fh.read(), filename=path)
        # every function in the file, method or module-level: ax's
        # guo_half_step_velocity(_collision.py) and limit_velocity_axial(_flow.py)
        # are module-level and DO belong to the flow path.
        for fn in [m for m in ast.walk(tree)
                   if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]:
                if not _is_flow_function(fn.name) or not _is_taichi(fn):
                    continue
                for line, ident in _loads(fn):
                    key = _matched(line, ident, T_VALUE_READS)
                    if key:
                        hits.append({"file": rel, "fn": fn.name, "line": line,
                                     "ident": ident, "kind": "T"})
                        continue
                    key = _matched(line, ident, STATE_READS)
                    if key:
                        hits.append({"file": rel, "fn": fn.name, "line": line,
                                     "ident": ident, "kind": "eos"})
                        continue
                    key = _matched(line, ident, GRAVITY_READS)
                    if key:
                        hits.append({"file": rel, "fn": fn.name, "line": line,
                                     "ident": ident, "kind": "g"})
    return {"hits": hits, "missing_files": missing}


def role_table(data) -> dict:
    """role x format cell = the hits that match that role's function names+reads."""
    table = {}
    for role, (marks, keys) in ROLES.items():
        row = {}
        for fmt, d in data.items():
            row[fmt] = [h for h in d["hits"]
                        if any(m in h["fn"].lower() for m in marks)
                        and _matched(h["line"], h["ident"], keys)]
        table[role] = row
    return table


def census(verbose=False) -> dict:
    data = {fmt: scan_format(files) for fmt, files in FORMATS.items()}
    table = role_table(data)
    print("== structural census: which T->flow roles exist, per format ==")
    fmts = list(FORMATS)
    print(f"  {'role':<28}" + "".join(f"{f:>10}" for f in fmts) + "   evidence")
    for role, row in table.items():
        line = f"  {role:<28}"
        ev = ""
        for f in fmts:
            n = len(row[f])
            line += f"{'LIVE ' + str(n) if n else 'DEAD':>10}"
        for f in fmts:
            if row[f]:
                h = row[f][0]
                ev = f"{h['file']}:{h['line']} {h['fn']}() reads {h['ident']}"
                break
        print(line + "   " + ev)
    for fmt, d in data.items():
        if d["missing_files"]:
            print(f"  [{fmt}] note: files not in tree {d['missing_files']}")
    if verbose:
        print("-- raw hits --")
        for fmt, d in data.items():
            for h in d["hits"]:
                print(f"  [{fmt}] {h['file']}:{h['line']} {h['fn']}() "
                      f"reads {h['ident']} ({h['kind']})")
    return data


# ---------------------------------------------------------------------------
# teeth: the pattern set must find 2D's live Sutherland branch
# ---------------------------------------------------------------------------
def self_test() -> int:
    data = census()
    table = role_table(data)
    print("== self-test: the census must find a channel it is known to have ==")
    vis = table["viscosity/tau from T"]
    if not (vis.get("2D") and vis.get("3D")):
        print("  NO TEETH: LBM2D/_flow.py:94 viscosity() reads get_TF(i) and "
              "LBM3D/_evolution.py:2155 does the same, yet the census reports "
              "'viscosity/tau from T' DEAD for them. Every DEAD verdict below "
              "would then be an artifact of the pattern set, not of the code.")
        return 1
    print(f"  found 2D mu(T) at {vis['2D'][0]['file']}:{vis['2D'][0]['line']} and "
          f"3D at {vis['3D'][0]['file']}:{vis['3D'][0]['line']} -> census has teeth")
    ax_hits = table["viscosity/tau from T"].get("ax", [])
    print(f"  ax viscosity/tau reads T in {len(ax_hits)} place(s) "
          f"{'(the parity gap this instrument exists to report)' if not ax_hits else ''}")
    src = os.path.join(SRC, "LBM_ax", "_io.py")
    with open(src, "r", encoding="utf-8") as fh:
        io_text = fh.read()
    setter = "set_viscosity_sutherland" in io_text
    print(f"  ax declares set_viscosity_sutherland in _io.py: {setter}; "
          f"kernels read T for viscosity: {bool(ax_hits)} "
          f"-> {'DECLARED BUT DEAD' if setter and not ax_hits else 'consistent'}")
    return 0


# ---------------------------------------------------------------------------
# measured legs (Taichi)
# ---------------------------------------------------------------------------
NR, NZ = 14, 16
STEPS = 200
NU_LU = 0.05
DARCY_LU = 2.0
ACC = 1e-5
SUTH_TS = 170.0
SUTH_ANCHOR_T = 305.0


def as_anchored(nu_lu=NU_LU, T=SUTH_ANCHOR_T, Ts=SUTH_TS, dx=1.0, dt=1.0):
    """Sutherland As that puts nu_lu on `nu_lu` at temperature T.

    The solver's default coefficients (As = 1.6e-6) are in physical Pa s, so on a
    dx = dt = 1 lattice they hand the kernel nu_lu ~ 1.8e-5 -- tau -> 0.5, omega -> 2,
    i.e. the over-relaxation edge, where the Darcy terminal relation no longer holds
    and the leg's magnitude stops meaning anything.  The quantitative half of this
    channel is gated with an anchored As in
    tests/axisym/test_ax_mu_of_temperature.py; the bench anchors the same way so its
    printed numbers are comparable to that oracle.
    """
    return nu_lu * (T + Ts) / T ** 1.5 * dx ** 2 / dt


def _fixture(t_field=305.0, t_top=None, mode="uniform", eos=None, tcalib=0.0,
             sutherland=False):
    """Prescribed-temperature Darcy fixture: axial body force, periodic z faces.

    ``mode='uniform'`` fills TF_S with ``t_field``; ``mode='gradient'`` ramps
    ``t_field`` -> ``t_top`` along r.  The field is written BEFORE init_simulation
    (so a live mu(T) would also seed the equilibrium correctly) and then frozen in
    time by pushing TF_delay/TS_delay out of reach -- the only difference between
    legs is the temperature the FLOW could read.  Returns the solver.
    """
    import numpy as np
    import taichi as ti

    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

    s = LBM2DAxialSolver(Lx=float(NR), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
                         isPoro=True, isThermal=True,
                         streaming_model=STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.visco = NU_LU
    if eos is not None:
        s.eos = eos
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.periodic, BC_FLOW.periodic]
    s.set_BCs(s.bc)
    s.solid.fill(0.5)
    s.coefDarcy.fill(DARCY_LU)
    s.coefForchheimer.fill(0.0)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, ACC, 0.0])
    s.set_fluid_Trange([250.0, 2300.0])
    s.set_solid_Trange([250.0, 2300.0])
    s.set_fluid_thermal_diff(0.05)
    tf = s.TF_S.to_numpy()
    lo = (t_field - float(s.TF_v_ref)) / float(s.TF_v_scale)
    if mode == "gradient":
        hi = ((t_top if t_top is not None else 900.0) - float(s.TF_v_ref)) / float(s.TF_v_scale)
        ramp = np.linspace(lo, hi, tf.shape[0])[:, None]
        tf[:, :] = np.broadcast_to(ramp, tf.shape)
    else:
        tf[:, :] = lo
    s.TF_S.from_numpy(tf)
    s.TS_S.from_numpy(tf)
    if tcalib:
        s.set_pyro_mass_tcalib(tcalib)
    if sutherland:
        # The solver's own default coefficients (LBM2D/_core.py:579,
        # LBM3D/_core.py:154) reproduce N2/air to a few percent over 300-1000 K
        # -- see the ladder in ax_nonisothermal_scales.py.  As is anchored so the
        # cold leg lands on NU_LU (see as_anchored's why).
        s.set_viscosity_sutherland(as_anchored(), SUTH_TS)
    s.init_simulation()
    s.TF_delay[None] = 1e12
    s.TS_delay[None] = 1e12
    return s


def _flow_state(s):
    return (s.rho.to_numpy().tobytes(), s.v.to_numpy().tobytes(),
            s.G_buffer.to_numpy().tobytes())


def _hashes(state):
    import hashlib
    return [hashlib.sha256(x).hexdigest()[:16] for x in state]


def _run(s, steps, fill_drho=False):
    for k in range(steps):
        if fill_drho:
            s.drho.fill(0.01)
        s.step()
    return _flow_state(s)


# leg name -> fixture kwargs (+ whether to feed drho every step)
LEGS = {
    "cold305":      dict(t_field=305.0),
    "hot900":       dict(t_field=900.0),
    "gradient":     dict(t_field=305.0, t_top=900.0, mode="gradient"),
    "eos_ideal":    dict(t_field=305.0, eos=1),
    "eos_incomp":   dict(t_field=305.0, eos=0),
    "armed_T900":   dict(t_field=900.0, tcalib=305.0, drho=True),
    "plain_T900":   dict(t_field=900.0, drho=True),
    "suth_T305":    dict(t_field=305.0, sutherland=True),
    "suth_T900":    dict(t_field=900.0, sutherland=True),
}

PAIRS = [
    ("null: uniform T 305 vs 900", "cold305", "hot900", True,
     "T is invisible to the flow iff this is identical"),
    ("profile: radial T ramp vs uniform 305", "cold305", "gradient", True,
     "a prescribed gradient also changes nothing"),
    ("eos: COMPRESSIBLE vs INCOMPRESSIBLE", "eos_ideal", "eos_incomp", True,
     "the declared EOS does nothing on this path"),
    ("TEETH: pyro TCalib armed vs off at T=900", "armed_T900", "plain_T900", False,
     "the one known live channel MUST move the flow"),
    ("mu(T): Sutherland leg 305 vs 900", "suth_T305", "suth_T900", False,
     "DEAD before the fix; must differ now. The quantitative oracle "
     "(flux ratio = mu(900)/mu(305) = 2.257) is gated in "
     "tests/axisym/test_ax_mu_of_temperature.py, which anchors As to nu_lu(305 K)."),
]


def run_child(leg, steps):
    import hashlib
    import json
    import logging

    import numpy as np
    import taichi as ti

    logging.disable(logging.CRITICAL)
    ti.init(arch=ti.cpu, offline_cache=True)
    spec = dict(LEGS[leg])
    feed = bool(spec.pop("drho", False))
    s = _fixture(**spec)
    st = _run(s, steps, fill_drho=feed)
    rho, v, G = st
    arr_v = s.v.to_numpy()
    out = {
        "leg": leg,
        "spec": {k: str(x) for k, x in spec.items()},
        "rho_sha": hashlib.sha256(rho).hexdigest()[:16],
        "v_sha": hashlib.sha256(v).hexdigest()[:16],
        "G_sha": hashlib.sha256(G).hexdigest()[:16],
        "umax": float(np.abs(arr_v).max()),
        # ring-weighted mean axial velocity: the caliber AGENTS mandates for V&V,
        # and the one whose ulp floor is measured inside the gate
        # (test_flux_metric_gain_and_ulp_floor).
        "u_flux": float((arr_v[:, :, 1] * (2.0 * np.pi * s.r_field.to_numpy()[:, None])
                         ).sum()
                        / (2.0 * np.pi * s.r_field.to_numpy()).sum()),
        "rho_mean": float(np.frombuffer(rho, dtype=np.float32).mean()),
        "visco_lu": float(s.visco),
        "viscosity_model": int(s.viscosity_model),
        # radial profile at the mid-z plane: what a coupling would bend
        "u_axis_z": [round(float(x), 9) for x in arr_v[0, :, 1]],
    }
    print("RESULT " + json.dumps(out))
    return 0


def _collect(steps):
    import json
    import subprocess
    legs = {}
    for name in LEGS:
        cmd = [sys.executable, os.path.abspath(__file__), "child", "--leg", name,
               "--steps", str(steps)]
        env = dict(os.environ)
        env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1", "TI_CPU_MULTI_THREAD": "0",
                    "PYTHONPATH": os.path.join(ROOT, "src")})
        p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                           env=env, cwd=ROOT)
        line = next((ln for ln in (p.stdout or "").splitlines()
                     if ln.startswith("RESULT ")), None)
        if line is None:
            print(f"  leg {name}: NO RESULT (rc={p.returncode}) "
                  f"{(p.stderr or '')[-300:]}")
            continue
        legs[name] = json.loads(line[len("RESULT "):])
    return legs


def jit_legs(steps=STEPS) -> int:
    print(f"== measured legs (nr={NR} nz={NZ}, AB+BGK, uniform poro 0.5, "
          f"Darcy_lu={DARCY_LU}, axial force {ACC}, {steps} steps, one process "
          f"per leg -- AGENTS: ~9 solvers in a process crash on kernel launch) ==")
    legs = _collect(steps)
    for name, d in legs.items():
        print(f"  {name:<12} umax={d['umax']:.6e}  u_flux={d['u_flux']:.6e}  "
              f"rho_mean={d['rho_mean']:.6f}  v_sha={d['v_sha']}  "
              f"rho_sha={d['rho_sha']}  visco={d['visco_lu']:.6f}")
    rc = 0
    print("-- pair verdicts --")
    for label, a, b, expect_same, note in PAIRS:
        if a not in legs or b not in legs:
            print(f"  {label}: INCOMPLETE (a leg did not run) -- no verdict")
            rc = 2
            continue
        same = (legs[a]["v_sha"] == legs[b]["v_sha"]
                and legs[a]["rho_sha"] == legs[b]["rho_sha"]
                and legs[a]["G_sha"] == legs[b]["G_sha"])
        verdict = "identical" if same else "DIFFERENT"
        flag = ""
        if expect_same and not same:
            flag = "  <-- coupling exists"
            rc = 1
        if (not expect_same) and same:
            flag = "  <-- NO TEETH (control leg did not move)"
            rc = 1
        print(f"  {label}: {verdict}{flag}   ({note})")
    if {"suth_T305", "suth_T900"} <= set(legs):
        a = legs["suth_T305"]["u_flux"]
        b = legs["suth_T900"]["u_flux"]
        expected = (900.0 ** 1.5 / (900.0 + SUTH_TS)) / (
            SUTH_ANCHOR_T ** 1.5 / (SUTH_ANCHOR_T + SUTH_TS))
        print(f"-- mu(T) magnitude --\n  flux(305)/flux(900) = {a / b:.4f}   "
              f"closed-form mu(900)/mu(305) = {expected:.4f}   "
              f"off by {100 * abs(a / b / expected - 1):.2f}%")
    if rc == 0:
        print("  read: null/profile/eos identical + TEETH leg different = the flow "
              "cannot see temperature except through the pyro gas source.")
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("mode", choices=["census", "self-test", "jit", "child"])
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--leg", default=None)
    args = ap.parse_args(argv)
    if args.mode == "census":
        census()
        return 0
    if args.mode == "self-test":
        return self_test()
    if args.mode == "child":
        if not args.leg or args.leg not in LEGS:
            print(f"unknown leg {args.leg!r}; choose from {sorted(LEGS)}")
            return 2
        sys.path.insert(0, os.path.join(ROOT, "src"))
        return run_child(args.leg, args.steps)
    return jit_legs(args.steps)


if __name__ == "__main__":
    sys.exit(main())

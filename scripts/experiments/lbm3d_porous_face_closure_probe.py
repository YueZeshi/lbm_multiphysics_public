#!/usr/bin/env python
"""Porous-form fixedValue face closure — 3D vs the 2D reference .

Why this probe exists: while re-narrowing the open-outlet contract
(`LBM3D._core._validate_species_boundary_contract`) it became clear that NO leg
anywhere in the repo puts a `fixedValue` face on a `mass_fraction_porous`
species — neither 2D (`test_ab_bgk_porous_default.py`) nor 3D
(`test_ab_bgk_porous_3d.py`).  The porous form books its inventory against
R = eps*rho_g and recovers S = sum(g)/R, so a face closure must stamp
sum(g) = R * Y_declared.  The two formats do it differently:

  * 2D  `LBM2D/_boundary._apply_mass_fraction_boundary` dispatches on the form
        and calls `apply_mass_fraction_fixed_AB(..., porous_R, porous_u, ...)`,
        i.e. the declared Y is delivered on the R scale.
  * 3D  `_species_fixed_face_present()` arms that dedicated kernel for the
        PLAIN form only, so a porous fixedValue face keeps the historical
        in-step NEE (`_scalarField.boundary_condition_scalar` ->
        `_bchandler_scalar.apply_NEE_scalar_face_AB`), whose fixedValue branch
        ends in `total_target = S * rho` (its own comment: "定值 (s_BC) 场景按
        S*rho 回退").  With rho != R the face delivers the declared fraction on
        the WRONG capacity scale, and the start-of-step net books
        `total > capacity` (flag 2) whenever rho > R.

Pre-registered predictions (written before running, per repo discipline):
  P1 plain 3D (control)   : face Y == declared to <1e-5, flags == 0.
  P2 porous 2D (reference): face Y == declared to <1e-5, flags == 0.
  P3 porous 3D            : either RuntimeError(flags=2) at the first step, or
                            face Y == declared * rho/R (eps 0.6, rho_g 1.2,
                            rho 1.0 -> factor 1.3889).
  P4 a porous-3D face Y at the DECLARED value would REFUTE the code reading
     (meaning the in-step NEE is porous-aware after all) — then add the missing
     leg instead of "fixing" anything.

POST-RUN ADJUDICATION (first run, recorded without touching the
predictions above):
  P1 held — plain 3D face Y 0.500000, closure 7.451e-09, flags 0, 40 steps clean.
  P3 held on both halves — porous 3D face sum(g) 0.5000 against R*Y 0.3600 =
     exactly rho/R = 1.3889 (closure 3.889e-01), then flags=32 at step 4 with a
     NEGATIVE STORED population (sp=A, slot q=2, -4.375e-03 at the INTERIOR
     corner (3,0,0) — the failure is not confined to the face).
  P4 did not fire.
  P2 was REFUTED, but not the way it looked at first: 2D's face capacity IS on
     the R scale (sum(g) 0.3600, closure 1.283e-08 — the `porous_R/porous_u`
     dispatch works), yet the run still hit flags=32 at step 3, raised inside the
     COLLISION (`_step_sources.py:288` checks the transient post-collision
     populations, so the stored fields read clean afterwards).
  New axis, found because a test leg XPASSed where this probe failed: the same 2D
  fixture with interior Y_A = 0.3 instead of 0.1 runs 20 steps COMPLETELY CLEAN
  (face Y 0.500000, closure 2.070e-08, flags 0).  So the 2D failure is
  CONTRAST-driven, not blanket: capacity scale and positivity limit are separate
  facts and are measured separately below (soft = 0.3 -> 0.5, sharp = 0.1 -> 0.5).
  P5 (pre-registered before the second run): 2D porous clean at soft, fails at
  sharp; 3D porous carries the rho/R bias at BOTH contrasts, and its positivity
  fails at both too if the mis-scaled amplitude is what poisons the collision.

Run (tiny grids; all legs fit in one process):
    .venv/Scripts/python.exe scripts/experiments/lbm3d_porous_face_closure_probe.py

SECOND RUN (5 legs, contrast-resolved) — P5 CONFIRMED, and it corrects the
"2D is not a usable reference" reading above, which came from a single
contrasts-blind run:
    porous2d soft 0.3->0.5 : sum(g) 0.3600 = R*Y, closure 1.035e-08, flags 0 (40 steps)
    porous2d sharp 0.1->0.5: same capacity, flags=32 at step 3 (collision-level)
    porous3d soft 0.3->0.5 : sum(g) 0.5000 vs R*Y 0.3600, closure 3.889e-01, flags 0
                             -> a SILENT 39 % capacity error, no crash
    porous3d sharp 0.1->0.5: same 3.889e-01 bias + flags=32 at step 4 (stored
                             negative population at the interior corner (3,0,0))
    plain3d  sharp         : control clean (closure 7.451e-09, flags 0)
So: 2D IS the port source for the capacity scale (its `porous_R/porous_u`
dispatch measures 1e-8), and the sharp-contrast positivity failure is a separate,
shared limit. 3D's defect is the capacity scale and it is SILENT at soft contrast
— which is the more dangerous half and the reason the 3D leg is the xfail pin.

THIRD RUN ( after the porous_R/porous_u dispatch port) — the port
closed the 3D capacity defect AND refuted the "shared sharp-contrast limit":

  ⚠ runs 1-2 of this post-port day printed STALE-TREE readings (sum_g 0.5000 /
    3.889e-1 verbatim) because a bare `python scripts/...` from a worktree
    resolves `import LBM` through the venv's editable install — the MAIN
    checkout — not the worktree src.  The probe now prints `LBM.__file__`;
    rule: pass PYTHONPATH=<worktree>/src explicitly.
  plain3d  sharp  : cap 1.0000, sum_g 0.5000, closure 7.451e-09, flags 0 (unchanged)
  porous3d sharp  : cap 0.7200, sum_g 0.3600, closure 3.104e-08, flags 0,
                    40 steps CLEAN (pre-port it fail-stopped at step 4)
  porous3d soft   : closure 2.070e-08, flags 0 (matches the promoted test leg)
  porous2d sharp  : flags=32 at step 3 (UNCHANGED — 2D's capacity scale was
                    always correct, so this fail-stop is a genuinely separate,
                    now-2D-only positivity defect)
  porous2d soft   : closure 1.035e-08, flags 0 (unchanged, reference)
  CROSS-FORMAT CONSISTENCY: plain3d and porous3d interior_Y coincide to 6
  decimals (sharp 0.219501, soft 0.359751) — one Y-field PDE, two capacity
  scales, exactly what the R-bookkeeping port should produce.
"""

from copy import deepcopy

import numpy as np

from LBM.app import run_case
from LBM.config._case_factory import build_case
from LBM.config._config_validator import validate_config

EPS = 0.6
RHO_G = 1.2
RHO = 1.0
Y_FACE = {"A": 0.5, "N2": 0.5}
Y_A_INT = 0.1


def _cfg(dim, name, form):
    faces = (("left", "right", "down", "up", "forward", "back") if dim == 3
             else ("left", "right", "down", "up"))
    cfg = build_case(
        dim=dim, nx=16 if dim == 2 else 6, ny=4,
        nz=1 if dim == 2 else 4,
        dx=1.0 / (16 if dim == 2 else 6), dt=1.0 / (16 if dim == 2 else 6) ** 2,
        name=name, chemistry=True, temperature=False,
        porous_media=form == "mass_fraction_porous", viscosity=0.05,
        bc=dict.fromkeys(faces, "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk")
    chemical = cfg["chemicalProperties"]
    template = deepcopy(chemical["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chemical["species"] = {k: deepcopy(template) for k in ("N2", "A")}
    chemical["inertSpecie"] = "N2"
    chemical["reactions"] = []
    chemical["diffusionForm"] = form
    if form == "mass_fraction_porous":
        chemical["porous"] = {"rho_g": RHO_G, "diffusionBasis": "pore"}
    for face, entry in cfg["boundaryCondition"].items():
        entry["chemical"] = ({"type": "fixedValue", **Y_FACE} if face == "right"
                             else {"type": "zeroGradient"})
    assert validate_config(cfg, dim=dim) == 0
    return cfg


def _seed(lb, shape, dim, y_int):
    """Uniform interior Y + the porous fields the form books against."""
    lb.rho.from_numpy(np.broadcast_to(np.float32(RHO), shape).copy())
    lb.v.fill(0)
    if getattr(lb, "_porous_field_ready", False):
        # 2D's injector broadcasts to (nx, ny) and takes q of shape (nx, ny, 2);
        # 3D broadcasts to (nx, ny, nz) with q of shape (..., 3).
        planar = shape[:2] if dim == 2 else shape
        eps = np.array(np.broadcast_to(EPS, planar), dtype=np.float64)
        rho_g = np.array(np.broadcast_to(RHO_G, planar), dtype=np.float64)
        q = np.zeros((*planar, dim), dtype=np.float64)
        lb.set_porous_transport_fields(eps=eps, rho_g=rho_g, q=q,
                                       diffusion_basis="pore")
    sp_a = [s for s in lb.species if not s.fix and not s.isInert][0]
    sp_a.S.from_numpy(np.broadcast_to(np.float32(y_int), shape).copy())
    lb.inertSpecie.S.from_numpy(np.broadcast_to(np.float32(1.0 - y_int), shape).copy())
    lb.init_kernel()
    if hasattr(lb, "_reset_pending_species_sources"):
        lb._reset_pending_species_sources()
    lb.drho.fill(0)
    for sp in lb.species:
        sp.dS.fill(0)
    lb._species_transport_error[None] = 0
    return sp_a


def leg(name, dim, form, steps=40, y_int=Y_A_INT):
    n = 16 if dim == 2 else 6
    cross = 4  # the loader thickness gate: walls need >=2 cells per direction
    shape = (n, cross, cross) if dim == 3 else (n, cross, 1)
    nq = 7 if dim == 3 else 5
    lb = run_case(_cfg(dim, name, form), steps=0)
    sp_a = _seed(lb, shape, dim, y_int)
    raised = None
    for step in range(1, steps + 1):
        try:
            lb.step()          # the real step: the face stamp lives inside it
        except RuntimeError as exc:
            raised = f"step {step}: {str(exc).split('(')[0].strip()}"
            # name the bad slot: negative and/or non-finite, where, how deep
            worst = (0.0, None, None, None, 0)
            for sp in [s for s in lb.species if not s.fix]:
                for q in range(nq):
                    full = sp.g_comp[q].to_numpy().astype(np.float64)
                    body = full[:n, :cross, :cross] if dim == 3 else full[:n, :cross]
                    bad = int(np.count_nonzero(~np.isfinite(body)))
                    finite = body[np.isfinite(body)]
                    value = float(finite.min()) if finite.size else 0.0
                    score = min(value, -1.0 if bad else 0.0)
                    if score < worst[0]:
                        pos = tuple(int(x) for x in np.unravel_index(body.argmin(), body.shape))
                        worst = (value, sp.name, q, pos, bad)
            print(f"    BAD {name}: sp={worst[1]} slot q={worst[2]} "
                  f"min_finite={worst[0]:.4e} non_finite={worst[4]} at {worst[3]}")
            break
    y = sp_a.S.to_numpy().astype(np.float64)
    # fields carry the padded shape, so [n-1] is the +x face in both formats
    face_y = float(y[n - 1].mean())
    interior_y = float(y[1:n - 1].mean())
    g_sum = 0.0
    for q in range(nq):
        g_sum += float(sp_a.g_comp[q].to_numpy().astype(np.float64)[n - 1].mean())
    cap_field = (lb.porous_R if getattr(lb, "_porous_field_ready", False)
                 else lb.rho)
    cap = float(cap_field.to_numpy().astype(np.float64)[n - 1].mean())
    flags = int(lb._species_transport_error[None])
    closure = abs(cap * face_y - g_sum) / max(abs(cap * face_y), 1e-30)
    print(f"{name:20s} form={form:21s} face_Y={face_y:.6f} declared={Y_FACE['A']} "
          f"face/declared={face_y / Y_FACE['A']:.6f} interior_Y={interior_y:.6f} "
          f"cap={cap:.4f} sum_g_face={g_sum:.6f} closure={closure:.3e} "
          f"flags={flags} raised={raised}")
    return dict(face_y=face_y, interior_y=interior_y, closure=closure,
                flags=flags, raised=raised, cap=cap)


if __name__ == "__main__":
    # Tree marker (bitwise-tool rule): a bare `python scripts/...` run resolves
    # `import LBM` through the venv's editable install — the MAIN checkout —
    # not this worktree's src.  Any reading from the wrong tree is a verdict
    # about the wrong commit; the marker makes the mismatch loud.
    import LBM
    print("LBM.__file__ =", LBM.__file__, flush=True)
    # The face/interior CONTRAST is a separate axis from the form: the first
    # run of this probe showed 2D porous passing at 0.3->0.5 and failing at
    # 0.1->0.5, so both contrasts are measured in both formats.
    out = {
        "plain3d_sharp": leg("mf3d_plain_fixed", 3, "mass_fraction", y_int=0.1),
        "porous3d_sharp": leg("mf3d_porous_fixed", 3, "mass_fraction_porous", y_int=0.1),
        "porous3d_soft": leg("mf3d_porous_soft", 3, "mass_fraction_porous", y_int=0.3),
        "porous2d_sharp": leg("mf2d_porous_fixed", 2, "mass_fraction_porous", y_int=0.1),
        "porous2d_soft": leg("mf2d_porous_soft", 2, "mass_fraction_porous", y_int=0.3),
    }
    print("\n-- adjudication vs the pre-registered predictions --")
    for key in out:
        r = out[key]
        print(f"{key:15s}: face_Y/declared = {r['face_y'] / Y_FACE['A']:.6f} "
              f"flags={r['flags']} raised={r['raised'] is not None}")
    print(f"rho/R with eps={EPS}, rho_g={RHO_G}, rho={RHO} -> "
          f"{RHO / (EPS * RHO_G):.6f} (the capacity-scale bias factor)")

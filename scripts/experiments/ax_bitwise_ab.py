"""A/B 位级不变性：strict 无化学腿在 A19 修复前后必须**逐位**相同。

A19 的注入写进了 `ab_step_fluid` / `aa_step_local_reverse` / `ab_step_fluid_plain`
三个步进内核。为了让「没开化学的算例一个 bit 都不动」可判，注入被
`if ti.static(self.LBM.chemistry):` 整体包住 ⇒ chemistry=False 时内核语句序列
与修复前逐字相同。本探针把这条断言变成可测对象：固定夹具 → 步进 N 步 →
对四个场取 SHA256。

用法（两棵树各跑一次，比对哈希；隔离树建法见 AGENTS「方法论铁律」）：

    git archive HEAD src | tar -x -C /tmp/ab_head      # 修复前
    PYTHONIOENCODING=utf-8 PYTHONPATH=/tmp/ab_head/src python \\
        scripts/experiments/ax_bitwise_ab.py           # 会打印 LBM.__file__
    PYTHONIOENCODING=utf-8 PYTHONPATH=src python \\
        scripts/experiments/ax_bitwise_ab.py           # 修复后

判据：两条腿的四场 SHA256 全等，且打印的 `LBM.__file__` 各自指向预期树
（否则 A/B 无效 —— 历史教训：develop/feat 混淆产生过假结论）。
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

import numpy as np
import taichi as ti

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Honour an explicitly selected source tree.  This used to insert the
# repository's own `src` UNCONDITIONALLY, which silently defeated the very
# procedure this file's docstring documents (`PYTHONPATH=<other tree>/src`):
# with the insert at position 0, BOTH runs imported this tree, so the "A/B"
# hashed the same code twice and every digest matched -- a green reading that
# witnessed nothing.  Insert only when no `src` was supplied.
if not any(p.rstrip("/\\").endswith("src") for p in sys.path):
    sys.path.insert(0, os.path.join(_ROOT, "src"))

import LBM  # noqa: E402  (打印来源以核验 A/B 树)
from LBM.LBM_ax import LBM2DAxialSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

# Name the tree you MEANT to run in this variable and a mismatch is a hard
# failure.  The lesson recorded above (a develop/feat mix-up that produced a
# confident false conclusion) is exactly what "print it and hope a human
# reads it" invites.
AB_EXPECT_SRC = os.environ.get("LBM_AB_EXPECT_SRC", "")

NR, NZ, STEPS = 17, 16, 200
#: Axial plug-flow velocity seeded into the `openz` legs (LU).  The face
#: closure's truncation error is O(u_face^2); at 1e-6 it is 1e-12 and invisible,
#: so these legs must carry a real face velocity to be about anything.  0.2 is
#: the order of the velocity the investigated case actually reaches at its
#: outlet face (0.294 LU measured, configs/studies/jet_bed_case1_ramp.yaml).
FACE_UZ = 0.2


def _case(fmt: str, thermal: bool, chemical: bool, reactive: bool = False,
          poro: bool = False, streaming=None, open_z: bool = False,
          below_band: bool = False):
    s = LBM2DAxialSolver(Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=5e-4, dt=5e-4,
                         isPoro=poro,
                         isThermal=thermal, isChemical=chemical,
                         streaming_model=streaming or STREAMING_MODEL.AB,
                         collision_model=COLLISION_MODEL.BGK)
    s.eos = 1
    s.visco = 2.5e-3
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    for f in range(4):
        s.set_TF_BC(f, BC.zeroGradient)
        s.set_TS_BC(f, BC.zeroGradient)
    s.set_fluid_Trange([300.0, 2000.0])
    s.set_solid_Trange([300.0, 2000.0])
    s.set_fluid_thermal_diff(1e-4)
    s.set_solid_thermal_diff(3.4e-7)
    s.solid.fill(0.6)
    s.rhos.fill(240.0)
    s.rho.fill(100.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.ext_f[None] = ti.Vector([0.0, 0.0, 0.0])
    if poro:
        # the Darcy branch has to be COMPILED and LIVE, not just present: the
        # mu(T) rewiring touched `beta = eps*nu*dc`, and a leg that never enters
        # that branch proves nothing about it.  A small axial force through a
        # known drag gives a steady, finite, non-zero velocity (liveness below).
        s.coefDarcy.fill(2.5)
        s.coefForchheimer.fill(0.0)
        # 1e-9, not 1e-6: with rho=100 the fixture's nu_lu = 2.5e-5 sits at the
        # omega -> 2 edge, and a stronger force makes the poro legs diverge before
        # 200 steps -- a leg that NaNs hashes reproducibly but measures nothing.
        s.ext_f[None] = ti.Vector([0.0, 1e-9, 0.0])
    if chemical:
        # 一反应一固一气的最小化学系统；`A = 0` ⇒ kr ≡ 0 ⇒ 订出的 dS/drho
        # 恒为 0，但**读取与清零路径与真实反应算例完全一致**。
        # 修复前 strict/plain 从不读 drho ⇒ 化学场存在与否对它们无影响；
        # 修复后若不把注入包进 ti.static(chemistry)，这条腿就会移动 ⇒ 判据在此。
        s.set_specie("gas", False, 1.0)
        s.set_specie("wood", True, 1.0, is_solid=True)
        s.set_specie_diff("gas", 1e-5)
        for f in range(4):
            s.set_species_BC(f, BC.zeroGradient)
        # reactive=False keeps kr == 0: the read/zero path is identical to a
        # production reaction but nothing moves. reactive=True actually burns
        # wood -- the only way to observe the moved species kernels.
        A = 20.0 if reactive else 0.0
        s.reactions.add_reaction("wood => 1 gas", A=A, Ea=0.0, Tmin=0.0,
                                 deltaH=0.0, name="AB-fixture")
        s.sp_FIX_S[0].fill(400.0)
        s.sp_S[0].fill(0.0)
    if thermal:
        s.TF_S.fill(np.float32((873.0 - 300.0) / 1700.0))
        s.TS_S.fill(np.float32((700.0 - 300.0) / 1700.0))
    if open_z:
        # The open-face scalar closure (_open_z_face_factor + rectifier
        # removal) lives ONLY behind a directed-open z face whose scalar BC is
        # zeroGradient -- 2026-11-15 it stopped being a switch and became the
        # standard path, so `s.set_TF_BC(f, BC.zeroGradient)` above plus a
        # directed bc[3] is what compiles that branch.  None of the legs above
        # does (bc[2]/bc[3] are walls), so "all six legs identical" would
        # witness nothing about it -- the same blindness the mu(T) round had to
        # cure by adding poro and AA legs.
        # Recipe copied from tests/axisym/test_ax_scalar_open_outflow.py::_duct,
        # the one directed-duct fixture in the repo with a MEASURED through-flow.
        # The face closure is an expansion in u_z AT THE FACE, so a leg that
        # never develops flow cannot see the order it is supposed to test: the
        # first attempt set `s.bc` raw and got umax = 4.6e-6, which the
        # observability self-check below correctly reads as VACUOUS.
        s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.inlet, BC_FLOW.outlet]
        s.set_BCs(s.bc)
        s.set_v_BC_value(2, [0.0, 0.15, 0.0])
        s.set_rho_BC_value(2, 1.0)
        s.set_rho_BC_value(3, 1.0)
        # A DEVELOPED plug flow, not a jet growing from the face stamp: with this
        # hand-built fixture the stamp never took (umax stayed 4.6e-6 through
        # set_BCs + set_v_BC_value + set_rho_BC_value + init_flow_strict, all
        # measured), and the closure under test reads `v_raw` AT THE FACE -- what
        # the leg needs is a face velocity, not one particular way of producing it.
        # Uniform u_z with uniform rho and uniform phi is an exact fixed point of
        # the interior transport, so any field difference between the first- and
        # second-order legs can only come from the face rebuild itself.
        s.v.fill(ti.Vector([0.0, FACE_UZ, 0.0]))
        s.v_raw.fill(ti.Vector([0.0, FACE_UZ, 0.0]))
    if below_band:
        # `Trange` is an affine map, not a clamp (ruling), so S < 0 is
        # a legal state.  At an open face a negative phi makes the rebuilt
        # population negative, and the positivity rectifier this batch removed
        # used to turn that into a per-step INJECTION of its magnitude.  A leg
        # with this fill is therefore expected to DIFFER from the pre-removal
        # tree -- it is the fix's tooth, not an inertness leg.
        s.TF_S.fill(np.float32(-0.02))
    s.init_simulation()
    if open_z:
        # `init_simulation()` seeds the SCALARS from S.  The strict format's own
        # population seed is `init_flow_strict()`, and the repo's measured duct
        # fixture calls it explicitly plus `t[None] = 1.0`
        # (tests/axisym/test_ax_scalar_open_outflow.py::_duct) -- without it the
        # inlet stamp never reaches the column it should advect into, and these
        # legs sit at umax = 4.6e-6 (measured), i.e. they would certify the
        # inertness of a face closure that has no face velocity to close on.
        s.flow.init_flow_strict()
        s.set_time_lattice(1.0)
    return s


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a, dtype=np.float64).tobytes())
    return h.hexdigest()[:16]


#: Relative difference at or below this is the LLVM statement-sequence band that
#: this repo already has precedent for (1-36 ulp of f32 after 200-1200 steps:
#: cf6de46a, b8ed0a6d).  Above it the two runs describe different fields.
ULP_BAND = 1e-5


def compare(dir_a: str, dir_b: str) -> int:
    """Size every difference between two --dump runs.

    Run the same leg set twice with `--dump A` / `--dump B` (one per tree) and
    this reports, per leg and per hashed array, max|delta| and max|delta| / max|value|.
    """
    a, b = Path(dir_a), Path(dir_b)
    if not a.is_dir() or not b.is_dir():
        print(f"NO TEETH: dump directory missing ({a} / {b})")
        return 2
    files = sorted(p for p in a.glob("*.npz") if (b / p.name).is_file())
    if not files:
        print("NO TEETH: no common npz files to compare")
        return 1
    worst_band = 0.0
    behaviour = []
    for p in files:
        za, zb = np.load(a / p.name), np.load(b / p.name)
        keys = sorted(set(za.files) & set(zb.files))
        if set(za.files) != set(zb.files):
            print(f"  {p.name}: ARRAY COUNT DIFFERS {za.files} vs {zb.files}")
            behaviour.append(p.name)
            continue
        line = []
        leg_worst = 0.0
        leg_abs = 0.0
        for k in keys:
            xa, xb = np.asarray(za[k], dtype=np.float64), np.asarray(zb[k], np.float64)
            if xa.shape != xb.shape:
                line.append(f"{k}: SHAPE")
                leg_worst = 1.0
                continue
            d = float(np.abs(xa - xb).max()) if xa.size else 0.0
            scale = float(np.abs(xa).max()) or 1.0
            rel = d / scale
            leg_abs = max(leg_abs, d)
            leg_worst = max(leg_worst, rel)
        tag = ("bitwise" if leg_worst == 0.0
               else "ULP BAND" if leg_worst <= ULP_BAND else "BEHAVIOUR")
        if tag == "BEHAVIOUR":
            behaviour.append(p.name)
        worst_band = max(worst_band, leg_worst)
        print(f"  {p.name:24s} max|delta|={leg_abs:.3e}  max rel={leg_worst:.3e}"
              f"  -> {tag}   ({len(keys)} arrays)")
    print(f"compared {len(files)} legs; classification band = rel <= {ULP_BAND:.0e}")
    if behaviour:
        print(f"BEHAVIOUR-LEVEL legs: {behaviour}")
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--legs", default=None,
                    help="comma-separated subset of leg labels to run. "
                         "One process per leg is also the cure for this "
                         "machine's ~9-solvers-per-process Taichi crash.")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--dump", default=None,
                    help="directory to write each leg's hashed arrays into "
                         "(npz), for --compare")
    ap.add_argument("--compare", nargs=2, default=None,
                    metavar=("DIR_A", "DIR_B"),
                    help="compare two --dump trees and report the size of every "
                         "difference: bitwise / ulp / BEHAVIOUR. Classifying a "
                         "digest mismatch without this is how a 1-ulp LLVM drift "
                         "gets read as a physics change (and the other way round).")
    args = ap.parse_args()
    if args.compare:
        return compare(*args.compare)
    steps = args.steps
    ti.init(arch=ti.cpu, offline_cache=False, default_fp=ti.f32)
    print(f"LBM.__file__ = {LBM.__file__}")
    if AB_EXPECT_SRC:
        want = os.path.normcase(os.path.abspath(AB_EXPECT_SRC))
        got = os.path.normcase(os.path.abspath(os.path.dirname(LBM.__file__)))
        if not got.startswith(want):
            print(f"AB TREE MISMATCH: LBM_AB_EXPECT_SRC={AB_EXPECT_SRC!r} but "
                  f"LBM was imported from {got!r}. Every digest below would be "
                  f"from the wrong tree; refusing to report.")
            return 2
        print(f"AB tree confirmed: {got}")
    digests = {}
    umaxes = {}
    # A leg is (label, kwargs, expectation).  "inert" = the digest MUST match the
    # other tree; "differs" = the digest MUST NOT match, because the leg is the
    # tooth that demonstrates the change bites somewhere (it is the only way to
    # tell "the change is inert" apart from "the change is unreachable").
    legs = (
        ("thermal only", {}, "inert"),
        ("chem, zero rate", {"chemical": True}, "inert"),
        ("chem, burning", {"chemical": True, "reactive": True}, "inert"),
        # the two legs below exist for the mu(T) rewiring of: they
        # compile the Darcy branch (beta = eps*nu*dc) and the AA kernels, which
        # the three legs above never trace (isPoro was never set, streaming was
        # always AB).  Without them "all legs identical" says nothing about
        # those 10 of the 24 rewired sites.
        ("poro darcy", {"poro": True}, "inert"),
        ("poro+chem burning", {"chemical": True, "poro": True,
                               "reactive": True}, "inert"),
        ("AA thermal", {"streaming": STREAMING_MODEL.AA}, "inert"),
        #: the open-face scalar closure rewrite -- a single
        # `_open_z_face_factor` definition now feeds BOTH the population rebuild
        # and the macro compensation, and the positivity rectifier is gone.
        # These two legs arm the closure, so they are the only ones that trace
        # the rewritten branch at all.
        ("openz thermal", {"thermal": True, "open_z": True}, "inert"),
        ("openz+chem burning", {"thermal": True, "chemical": True,
                                "reactive": True, "open_z": True}, "inert"),
        # teeth: expected to MOVE against the pre-change tree.
        # `openz 2nd-order face` was deleted 2026-11-15: the order is no longer
        # an arm (there is only the full D2Q5 equilibrium factor), so a leg
        # claiming to differ by order would compare a path against itself.
        ("openz below-band", {"thermal": True, "open_z": True,
                             "below_band": True}, "differs"),
    )
    # strict is the only format since the plain-f Zhou2008 kernels were
    # removed , so the matrix is 1 x N rather than 3 x 3.
    fixed = dict(fmt="strict", thermal=True, chemical=False)
    wanted = None
    if args.legs:
        wanted = {s.strip() for s in args.legs.split(",") if s.strip()}
        unknown = wanted - {label for label, _k, _e in legs}
        if unknown:
            print(f"UNKNOWN LEG(s): {sorted(unknown)}; available: "
                  f"{[label for label, _k, _e in legs]}")
            return 2
    for label, kw, _expect in legs:
        if wanted is not None and label not in wanted:
            continue
        arg = dict(fixed)
        arg.update(kw)
        fmt = arg.pop("fmt")
        s = _case(fmt, **arg)
        for _ in range(steps):
            s.step()
        fields = [s.rho.to_numpy(), s.v.to_numpy(),
                  s.TF_S.to_numpy(), s.TS_S.to_numpy()]
        if arg["chemical"]:
            # the scalar half carries the species kernels too --
            # hashing only rho/v/TF/TS leaves that moved region
            # unobserved.
            fields += [s.sp_S[0].to_numpy(),
                       s.sp_FIX_S[0].to_numpy()]
        drho_left = float(np.abs(s.drho.to_numpy()).max())
        extra = ""
        if arg["chemical"]:
            extra = (f"   sum(sp)={float(s.sp_S[0].to_numpy().sum()):.6e}"
                     f"   sum(fix)={float(s.sp_FIX_S[0].to_numpy().sum()):.6e}")
        digest = _sha(*fields)
        digests[(fmt, label)] = digest
        finite = all(np.isfinite(f).all() for f in fields)
        umax = float(np.abs(s.v.to_numpy()).max())
        umaxes[(fmt, label)] = (umax, finite)
        if args.dump:
            # A digest that differs says "not bitwise"; it does NOT say by how
            # much, and this repo's own record separates a harmless LLVM
            # statement-sequence drift (1-36 ulp) from a behaviour change.
            # Dumping the hashed arrays makes that difference measurable instead
            # of argued about.
            out = Path(args.dump)
            out.mkdir(parents=True, exist_ok=True)
            slug = (label.replace(", ", "_").replace("+", "_").replace(" ", "_"))
            np.savez_compressed(out / f"{slug}.npz",
                                **{f"f{i}": np.asarray(f, dtype=np.float64)
                                   for i, f in enumerate(fields)})
        # For the openz legs, report the two face columns: this is what makes
        # "the rectifier could not have fired here" a MEASUREMENT instead of a
        # hope.  The rebuild is r*w*phi*(1 +- 3 u_z) (plus the second-order
        # terms when armed); it can only go negative if the face phi < 0 or
        # |u_z| > 1/3, so print both.
        face = ""
        if kw.get("open_z"):
            tf = np.asarray(s.TF_S.to_numpy(), dtype=np.float64)
            uz = np.asarray(s.v.to_numpy(), dtype=np.float64)[..., 1]
            face = (f"   facePhi=[{tf[:, 0].min():+.4f},{tf[:, -1].min():+.4f}]"
                    f" faceUz=[{uz[:, 0].min():+.4f},{uz[:, -1].max():+.4f}]")
        print(f"{fmt:7s} {label:20s} SHA256[:16] = {digest}"
              f"   sum(rho)={float(s.rho.to_numpy().sum()):.12e}"
              f"   max|drho|={drho_left:.1e}   umax={umax:.3e}"
              f"   finite={finite}{extra}{face}")
    print("\n判据：同一 label 在修复前后两棵树上 SHA 全等（expect=inert）-> 改动未污染"
          "无关路径；expect=differs 的腿必须不同，否则它没有牙。")
    # Activity self-check: a leg whose fields never moved proves nothing
    # about the path it is supposed to exercise (repo rule: every gate
    # needs a liveness check).
    print("")
    ran = [label for label, _kw, _e in legs if ("strict", label) in digests]
    skipped = [label for label, _kw, _e in legs if label not in ran]
    if skipped:
        print(f"  legs NOT in this run (their checks are skipped, not passed): "
              f"{skipped}")

    def pair(name, left, right, blocking):
        """Compare two digests, or say SKIP when a leg is absent from this run.

        A missing leg must never read as green -- `digests[missing]` would
        KeyError, and a silent `!=` on two absent keys would report VACUOUS for
        something that was simply not run.  And SKIP must not read as PASS: the
        first version of this helper built its keys as `(S, label)` where `S` was
        already the 1-tuple `("strict",)`, so every lookup missed, all four
        checks printed SKIP, and the run exited 0 with the ordering guard dead
        (the repo's own failure class: a check that witnesses nothing while
        looking like a check).
        """
        ka, kb = ("strict", left), ("strict", right)
        if ka not in digests or kb not in digests:
            print(f"strict  {name:24s} SKIP (a leg of the pair was not run)")
            return None
        moved = digests[ka] != digests[kb]
        print(f"strict  {name:24s} "
              + ("ACTIVE (fields differ)" if moved else "VACUOUS (identical)"))
        if blocking and not moved:
            return False
        return True

    checks = [
        pair("burning vs zero-rate", "chem, burning", "chem, zero rate", True),
        # The closure must be REACHED: arming openZScalarBC has to move the field
        # against the same fixture with the knob OFF ("thermal only"), otherwise
        # these legs are the inertness of a branch that never ran.
        pair("openz vs closed face", "openz thermal", "thermal only", True),
        # And the ORDER must be observable: identical 1st/2nd-order digests mean
        # the face velocity is ~0, i.e. the fixture cannot see the term (this is
        # the check that caught the first version of these legs, which set the
        # faces but never developed flow: umax 4.6e-6).
        pair("2nd-order vs 1st-order", "openz 2nd-order face",
             "openz thermal", True),
        pair("below-band vs in-band", "openz below-band", "openz thermal", False),
    ]
    if all(c is None for c in checks):
        # A run in which NOT ONE observability guard could fire must not exit 0.
        print("NO TEETH: no observability guard had both of its legs in this run "
              "-- digests printed here certify nothing.")
        return 1
    if any(c is False for c in checks):
        print("VERDICT BLOCKED: the open-face closure or its order knob is "
              "not observable on this fixture.")
        return 1
    # Every leg must be alive: a frozen or NaN leg hashes just as reproducibly and
    # would let "identical on both trees" witness nothing (repo rule -- each (b)
    # conservation gate ships with its own liveness check).
    problems = []
    for label in ran:
        umax, finite = umaxes[("strict", label)]
        if not finite:
            problems.append(f"{label} (not finite)")
            continue
        if label.startswith("poro") and not umax > 0.0:
            problems.append(f"{label} (umax == 0: the Darcy branch never drove flow)")
        if label.startswith("openz") and not umax > 1e-3:
            problems.append(f"{label} (umax {umax:.1e}: no through-flow, the face "
                            f"closure has nothing to rebuild differently)")
            continue
        print(f"  liveness {label:22s} umax={umax:.3e}  ACTIVE")
    if problems:
        print(f"VERDICT BLOCKED: {len(problems)} leg(s) not alive: {problems} "
              f"-- identical digests on a dead leg are not evidence.")
        return 1
    expect_of = {label: expect for label, _kw, expect in legs}
    inert = [label for label in ran if expect_of[label] == "inert"]
    teeth = [label for label in ran if expect_of[label] == "differs"]
    print(f"Verdict: the change is bitwise inert only when the two trees print "
          f"identical digests on all {len(inert)} inert legs AND every leg is "
          f"alive AND the {len(teeth)} tooth legs differ.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""``shapeFactor``: one config key, two same-named storages, three readers.

Probe for the *split-field* defect class -- the same family as the LBM_ax
``_MODEL_ATTRS`` property-bridge rule ("setter 写入名必须逐字登记"), where a
name that is written in one place and read in another can silently land on a
different object.  Here the two objects were literally both called
``shapeFactor`` (line numbers as *found*, before this cleanup):

    LBM2D/_thermal.py:70   TemperatureSolid.shapeFactor  <- written by
    LBM2D/_io.py:293       set_solid_shape_factor()
    LBM2D/_thermal.py:107  kappa *= self.shapeFactor[None]        (conduction)

    LBM2D/_core.py:627     solver-level self.shapeFactor <- NO writer anywhere
    LBM2D/_evolution.py:817  h_sav = ... * self.shapeFactor[None] (AA exchange)
    LBM2D/_step_sources.py:752 h_sav = ... * self.shapeFactor[None] (AB exchange)

So the gas-solid exchange coefficient was multiplied by a *permanently 1.0*
twin of the configured factor.  Today that is invisible (1.0 is the default and
no config in ``configs/`` sets the key -- ``_case_factory`` emits it at 1.0 and
``_config_loader`` skips the call at 1.0).  The hazard is the wiring: whoever
next tries to make the exchange term shape-corrected will write
``self.shapeFactor`` on the *solver* and light up conduction instead, or vice
versa, with nothing complaining.  It is the one route by which this repo's
"no silent degradation" red line can still be crossed here.

LBM3D (``_core.py:165``) and LBM_ax (``_core.py:596``, ``TS_shapeFactor``) carried
the field with *no* reader and *no* setter at all, so
``thermalPropertiesSolid.shapeFactor: 1.5`` reached
``lb.set_solid_shape_factor(...)`` and died as a bare ``AttributeError`` from
inside the loader -- loud, but unnamed, and it advertised support that is not
there.  The ax twin was worse still: never initialised, so it read ``0.0``.

Fixed in this tree: the solver-level twins are gone, both 2D exchange readers
drop the ``* self.shapeFactor[None]`` no-op (``shapeFactor`` stays a
*conduction-only* knob -- every documented statement in this repo describes it
as a conduction/conductivity correction), and
``SharedIOMixin.set_solid_shape_factor`` refuses the call by name for 3D/ax
while ``LBM2D/_io.py`` overrides it.  Whether a cut-cell's S/V should also
carry the cylinder->sphere factor (S/V = 2/R cyl vs 3/R sphere) is an open
*physics* question, deliberately not answered here.

Legs (each is a *report*; the verdict is computed against the post-fix
contract, so a pre-fix tree exits 1 with the defect named):

    split    -- which storage the setter writes, which storage each reader sees,
                measured through the kernel (``TS.conductivity()`` for
                conduction, one-step uniform-field gas-solid heating for
                exchange) rather than through ``description()``.
    hash     -- fixed BGK + CONSTANT-diffusivity thermal fixture, 50 steps,
                SHA256 per field.  Both the shapeFactor legs and the
                no-shapeFactor leg must be bit-identical while the factor is
                1.0: this is the neutrality A/B for the cleanup, and BGK +
                CONSTANT is chosen deliberately so the MRT flux-rate (H3
                mirror) and the Specie MRO (H1 mirror) fixes are inert on it.
                One process cannot A/B two trees, so the *bit-neutrality of the
                x1.0 removal* is judged by running this leg twice -- HEAD via
                ``git archive HEAD src | tar -x -C _tmp/ab_head`` (verify
                ``LBM.__file__`` resolves inside the isolated tree) and the
                working tree -- and diffing the digest table.  A dropped
                multiply by exactly 1.0 is IEEE-exact in principle, but LLVM
                statement-sequence reassociation has bitten this repo twice.
    refusal  -- LBM3D / LBM_ax: is there a named owner for the setter, and what
                does it do?

Usage:
    .venv/Scripts/python.exe scripts/experiments/lbm2d_shape_factor_probe.py
    .venv/Scripts/python.exe scripts/experiments/lbm2d_shape_factor_probe.py split
    .venv/Scripts/python.exe scripts/experiments/lbm2d_shape_factor_probe.py hash
    .venv/Scripts/python.exe scripts/experiments/lbm2d_shape_factor_probe.py refusal
"""
import hashlib
import logging
import os
import sys

import numpy as np

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("TI_CPU_MULTI_THREAD", "0")

sys.path.insert(0, "src")

import taichi as ti  # noqa: E402

from LBM.LBM2D import LBM2DSolver  # noqa: E402
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL  # noqa: E402

logging.disable(logging.CRITICAL)

# ── fixture magnitudes ────────────────────────────────────────────────
NX, NY = 8, 6
DX, DT = 1e-3, 1e-4
T_REF, T_SCALE = 300.0, 1000.0
S_HOT, S_COLD = 0.60, 0.30          # 900 K gas / 600 K solid
SOLID, RHOS = 0.5, 315.0
EXC_H = 50.0                        # exchangeCoef [W/m2K]
EXC_SV = 200.0                      # exchangeSurface [1/m]
VISCO = 1e-4
STEPS = 50
FACTOR = 0.5                        # the probe's non-trivial shape factor
CELL = (NX // 2, NY // 2, 0)

notes: list[str] = []
fails: list[str] = []


def _build(name, stream=True, chemical=False):
    """Uniform-temperature 2D thermal solver, all faces periodic, AB + BGK.

    BGK and CONSTANT diffusivities are pinned on purpose: the hash leg is the
    neutrality A/B for *this* cleanup, and must not also carry the H3 flux-rate
    or H1 Specie-MRO changes.
    """
    s = LBM2DSolver(
        X=NX * DX, Y=NY * DX, Z=1e-4, dx=DX, dt=DT, name=name,
        isThermal=True, isChemical=chemical,
        collision_model=COLLISION_MODEL.BGK,
        streaming_model=STREAMING_MODEL.AB,
    )
    s.visco[None] = VISCO
    s.set_fluid_Trange([T_REF, T_REF + T_SCALE])
    s.set_solid_Trange([T_REF, T_REF + T_SCALE])
    # Temperature init order (AGENTS): seed S *before* init_simulation(), else
    # g_comp stays zero and the field collapses to the floor.
    s.TF.S.fill(S_HOT)
    s.TS.S.fill(S_COLD)
    s.solid.fill(SOLID)
    s.rhos.fill(RHOS)
    s.init_simulation()
    s.set_BCs([BC_FLOW.periodic] * 4)
    for f in range(4):
        s.set_TF_BC(f, BC.periodic)
        s.set_TS_BC(f, BC.periodic)
    s.TS.exchangeCoef.fill(EXC_H)
    s.TS.exchangeSurface.fill(EXC_SV)
    # TF/TS come up as THERMAL_DIFF_MODEL.CONSTANT by default (_thermal_base.py);
    # that is the point of this fixture -- a CONSTANT field keeps the MRT bake
    # out of the picture entirely.
    s.init_kernel()
    return s


def _fields_np(s):
    return {k: np.asarray(v.to_numpy(), dtype=np.float32)
            for k, v in (("TF", s.TF.S), ("TS", s.TS.S),
                         ("rho", s.rho), ("v", s.v))}


def _sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


# ── kernel-visible reads ─────────────────────────────────────────────
@ti.kernel
def _cond_kernel(ts: ti.template(), out: ti.template(),
                 x: ti.i32, y: ti.i32, z: ti.i32):
    out[None] = ts.conductivity([x, y, z])


def conduction_kappa(s):
    """What the *conduction* kernel sees as solid conductivity, at one cell."""
    out = ti.field(float, shape=())
    _cond_kernel(s.TS, out, *CELL)
    return float(out[None])


def exchange_heat_per_step(s, steps=1):
    """Solid temperature rise over `steps` -- uniform fields, so the only
    source term left is gas-solid exchange (conduction carries no flux)."""
    before = float(np.mean(s.TS.S.to_numpy()))
    for _ in range(steps):
        s.step()
    return float(np.mean(s.TS.S.to_numpy())) - before


# ── legs ─────────────────────────────────────────────────────────────
def leg_split():
    """Where does the configured factor actually land?"""
    print(f"conduction reader = TS.conductivity() at {CELL};")
    print("exchange reader     = mean TS.S rise over 1 step, uniform fields")
    print(f"{'storage':<26} {'factor=1.0':>12} {'factor=0.5':>12} {'ratio':>9}")
    print("-" * 63)
    rows = {}
    for factor in (1.0, FACTOR):
        s = _build(f"sf_split_{factor}")
        s.set_solid_shape_factor(factor)
        rows[factor] = (conduction_kappa(s), exchange_heat_per_step(s))
    for label, idx in (("conduction (kappa)", 0), ("exchange (h_sav)", 1)):
        a, b = rows[1.0][idx], rows[FACTOR][idx]
        ratio = b / a if a else float("nan")
        print(f"{label:<26} {a:>12.6e} {b:>12.6e} {ratio:>9.4f}")
    # Which storages exist, and which one did the setter write?
    written = float(np.asarray(s.TS.shapeFactor.to_numpy()))
    twin = getattr(s, "shapeFactor", None)
    twin_v = float(np.asarray(twin.to_numpy())) if twin is not None else None
    print(f"set_solid_shape_factor({FACTOR}) wrote TS.shapeFactor = {written}")
    print(f"solver-level self.shapeFactor = "
          f"{'<absent>' if twin_v is None else twin_v}")
    if written != FACTOR:
        fails.append(f"setter no longer writes TS.shapeFactor (got {written})")
    if twin_v is not None:
        fails.append(
            f"solver-level self.shapeFactor still present (= {twin_v}): the "
            "AB/AA exchange readers multiply by this permanently-1.0 twin of "
            "the configured factor -- one name, two storages, one writer")
    if abs(rows[FACTOR][0] / rows[1.0][0] - FACTOR) > 1e-5:
        fails.append("conduction stopped honouring the factor (contract of "
                     "tests/scalar/test_lbm2d_rosseland.py)")
    notes.append(
        "the factor is a *conduction* correction in this repo's own words "
        "(docs/LBM_TOOLBOX_PLUGIN.en.md:202, the loader log line, and "
        "'scales molecular part only'); whether a cylinder->sphere factor "
        "should also rescale h*S_v (S/V = 2/R cyl vs 3/R sphere) is an "
        "open PHYSICS question, deliberately not answered by removing the "
        "dead twin -- it needs its own benchmark")
    return rows


def leg_hash():
    """Neutrality A/B: at the default factor the run must not move a bit."""
    print(f"BGK + CONSTANT diffusivity, {NX}x{NY} periodic, {STEPS} steps")
    print(f"{'leg':<16} " + " ".join(f"{k:>18}" for k in ("TF", "TS", "rho", "v")))
    print("-" * 88)
    out = {}
    for label, factor in (("default (no call)", None), ("explicit 1.0", 1.0),
                          (f"explicit {FACTOR}", FACTOR)):
        s = _build(f"sf_hash_{label.split()[0]}")
        if factor is not None:
            s.set_solid_shape_factor(factor)
        fields = _fields_np(s)
        for _ in range(STEPS):
            s.step()
        fields = _fields_np(s)
        shas = {k: _sha(v) for k, v in fields.items()}
        out[label] = shas
        print(f"{label:<16} " + " ".join(f"{shas[k]:>18}" for k in ("TF", "TS", "rho", "v")))
    neutral = [k for k in ("default (no call)", "explicit 1.0")
               if out[k] != out["default (no call)"]]
    if neutral:
        fails.append(f"shapeFactor=1.0 is NOT neutral vs no call: {neutral}")
    if out[f"explicit {FACTOR}"] == out["explicit 1.0"]:
        print("note: the 0.5 leg is bitwise unchanged -- expected while the "
              "only live reader is conduction and the field is uniform (no "
              "gradient => no conductive flux); the exchange leg in `split` "
              "is what makes the factor observable.")
    return out


def leg_refusal():
    """LBM3D / LBM_ax: a named owner, or a bare AttributeError?"""
    from LBM.LBM3D import LBM3DSolver
    from LBM.LBM_ax import LBM2DAxialSolver

    print(f"{'format':<10} {'setter present?':>15} {'call ->':>10}  message")
    print("-" * 78)
    for label, make in (
        ("LBM3D", lambda: LBM3DSolver(X=4e-3, Y=4e-3, Z=4e-3, dx=1e-3, dt=1e-4,
                                      name="sf_3d", isThermal=True,
                                      collision_model=COLLISION_MODEL.BGK,
                                      streaming_model=STREAMING_MODEL.AB)),
        ("LBM_ax", lambda: LBM2DAxialSolver(Lx=4e-3, Ly=4e-3, nz=4, dx=1e-3,
                                            dt=1e-4, name="sf_ax",
                                            isThermal=True)),
    ):
        try:
            s = make()
        except Exception as exc:                      # construction problems
            fails.append(f"{label}: could not build ({type(exc).__name__}: {exc})")
            continue
        has = hasattr(s, "set_solid_shape_factor")
        kind, msg = ("<absent>", "")
        if has:
            try:
                s.set_solid_shape_factor(FACTOR)
                kind, msg = "returned", "no refusal"
            except NotImplementedError as exc:
                kind, msg = "NotImplementedError", str(exc)[:44]
            except Exception as exc:
                kind, msg = type(exc).__name__, str(exc)[:44]
        print(f"{label:<10} {str(has):>15} {kind:>10}  {msg}")
        notes.append(f"{label}: shapeFactor storage "
                     f"{'present' if getattr(s, 'shapeFactor', None) or getattr(s, 'TS_shapeFactor', None) else 'absent'} "
                     "in the field set")
        if not has:
            fails.append(f"{label}: no set_solid_shape_factor at all -- the "
                         "loader's call raises a bare AttributeError naming no "
                         "mechanism")
        elif kind != "NotImplementedError":
            fails.append(f"{label}: setter exists but {kind!r} -- expected an "
                         "explicit NotImplementedError naming the unwired state")


LEGS = {"split": leg_split, "hash": leg_hash, "refusal": leg_refusal}


def main():
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64,
            log_level=ti.ERROR)
    which = [a for a in sys.argv[1:] if a in LEGS] or list(LEGS)
    for name in which:
        print()
        print(f"=== {name} ===")
        LEGS[name]()
    if notes:
        print()
        print("NOTES:")
        seen = set()
        for n in notes:
            if n not in seen:
                seen.add(n)
                print("  " + n)
    print()
    if fails:
        print("FINDINGS:")
        for f in dict.fromkeys(fails):
            print("  " + f)
        sys.exit(1)
    print("shapeFactor: one storage, one writer, every reader on it; "
          "3D/ax refuse by name")


if __name__ == "__main__":
    main()

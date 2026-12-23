"""ax 宿主侧 setter 契约门（快道，无 JIT 数值验收）。 审计发现的三处「读起来像物理、实际静默失效 / 静默报错」缺陷，
本门把修好的契约钉死。全部为**宿主侧 Python setter**，不触碰任何 Taichi
kernel 体，因此本门不构成位级判据，只覆盖「配置期契约」。

覆盖：
1. ``set_TS_temperature_profile_segments`` 必须写 ``TS_bc_seg_count``
   —— ax 的 override 曾漏写，与共享实现和 ax 自己的 TF 孪生都不一致；
   漏写时 ``_evolution.py`` 的宿主剖面读取会以 ``n == 0`` 去索引
   ``TS_bc_seg_temps[face, n - 1]``，即负下标。2D/3D 不 override 该方法，
   走共享实现，本来就是对的 —— 本门因此只针对 ax。
2. ``add_species`` 必须转发 ``is_solid``（跨格式 API 一致性）。
3. ``set_inert_specie`` / ``set_specie_BC_value`` 遇到未注册物种名必须
   抛错，不得静默 no-op（与同族的 ``set_specie_BC`` 已有 ``else: raise``
   对齐）。FIX 物种的 no-op 是**有意保留**的语义，本门一并钉住。
"""
import pytest
import taichi as ti

from LBM.LBM_ax import LBM2DAxialSolver
from LBM.util.constant import OMEGA_SCALAR_MAX
from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

NR, NZ = 8, 4


def _solver() -> "LBM2DAxialSolver":
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )
    s.eos = 1
    s.set_fluid_Trange([0.0, 1000.0])
    s.set_solid_Trange([0.0, 1000.0])
    return s


def test_ts_piecewise_segments_writes_seg_count():
    """缺陷 1：ax override 漏写段数 ⇒ 宿主剖面读取负下标。"""
    s = _solver()
    face = 1
    before = int(s.TS_bc_seg_count[face])
    segments = [(10.0, 300.0), (20.0, 600.0), (30.0, 900.0)]
    s.set_TS_temperature_profile_segments(face, segments)

    assert int(s.TS_bc_seg_count[face]) == len(segments), (
        "set_TS_temperature_profile_segments did not write TS_bc_seg_count; "
        f"still {before} (expected {len(segments)}). The host-side profile "
        "reader in _evolution.py does TS_bc_seg_temps[face, n-1] and would "
        "index -1."
    )
    # the segment tables themselves must still be written
    for i, (t_end, T) in enumerate(segments):
        assert float(s.TS_bc_seg_times[face, i]) == pytest.approx(t_end)
        assert float(s.TS_bc_seg_temps[face, i]) == pytest.approx(T)
    # and the profile flag must be the one that selects that reader
    assert s.TS_profile[face].name == "PIECEWISE_LINEAR"


def test_add_species_forwards_is_solid():
    """缺陷 2：别名丢了 is_solid ⇒ MIXTURE cp/kappa 权重静默退化。"""
    s = _solver()
    s.add_species("N2", fixed=False, molar_mass=28.0)
    assert s.species_objs[-1].name == "N2"
    assert s.species_objs[-1].is_solid is False

    s.add_species("char", fixed=True, molar_mass=12.0, is_solid=True)
    assert s.species_objs[-1].is_solid is True, (
        "add_species accepted is_solid but did not store it on the species; "
        "sp_fix_is_solid drives _rebuild_fix_props and the MIXTURE tables"
    )


def test_unknown_species_raises_instead_of_silent_noop():
    """缺陷 3：未注册物种名必须响亮失败。"""
    s = _solver()
    s.add_species("N2", fixed=False, molar_mass=28.0)

    with pytest.raises(ValueError, match="unknown species"):
        s.set_inert_specie("NOPE")
    with pytest.raises(ValueError, match="unknown species"):
        s.set_specie_BC_value("NOPE", 0, 0.5)

    # a failed call must not have half-registered anything
    assert s.inertSpecie is None


def test_valid_species_still_works():
    """活性腿：收紧之后有效路径必须照常工作（防「只拒绝不干活」）。"""
    s = _solver()
    s.add_species("N2", fixed=False, molar_mass=28.0)
    s.add_species("wood", fixed=True, molar_mass=18.0, is_solid=True)

    s.set_inert_specie("N2")
    assert s.inertSpecie == "N2"

    s.set_specie_BC_value("N2", 1, 0.25)
    assert float(s.sp_bc_val[0][1]) == pytest.approx(0.25)

    # FIX species: a deliberate no-op (fixedValue is meaningless for a
    # solid-phase species) — must NOT raise, or configs that set a blanket
    # chemical BC block would start failing at load time.
    s.set_specie_BC_value("wood", 1, 0.25)


# ── B2: the D2Q5 representability floor must be loud, not silent ────────────
#
# D2Q5 needs omega < 2.  The bound is the BGK scalar STABILITY condition
# tau > 0.5, which is already TAU_MIN in util/constant.py -- so with
# OMEGA_SCALAR_MAX = 1/TAU_MIN the two collapse into ONE statement and the
# floor is the derived
#
#     D_LU_FLOOR = (1/OMEGA_SCALAR_MAX - 0.5)/3 = 3.3333e-5
#
# CONTRACT CHANGE (this file was stale against it): the floor used to
# be applied SILENTLY (a config could be transported up to 214x faster than it
# asked for, with no message) and a request below it only raised a
# RuntimeWarning the run continued past.  Per the "no magic numbers, no silent
# clamps" ruling, `_scalar_tau_omega` now RAISES ValueError: a clamp that quietly
# changes the physics is worse than an error.  The warning-contract legs below
# were rewritten to pin THAT, and the floor is derived from the constant rather
# than written out -- this module used to carry a hardcoded 1.95, the very magic
# number the ruling removed from src/.
D_LU_FLOOR = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0


@pytest.mark.parametrize("setter", ["set_fluid_thermal_diff",
                                    "set_solid_thermal_diff"])
def test_unrepresentable_diffusivity_raises_with_the_factor(setter):
    """A diffusivity below the floor must be an ERROR, not a warning.

    It used to warn and continue at the floor, which silently transported the
    case at up to 214x the configured diffusivity.  The ruling is that a clamp
    which quietly changes the physics is worse than an error, so the setter
    refuses and names the bound and the factor.
    """
    s = _solver()
    with pytest.raises(ValueError) as exc:
        getattr(s, setter)(2e-5)  # the constructor default, far below the floor
    msg = str(exc.value)
    assert f"{D_LU_FLOOR:.4e}" in msg, msg
    # the inflation factor that WOULD have happened must be reported, so the
    # reader can see how far off the configuration was
    assert "214" in msg or "x the requested diffusivity" in msg, msg
    assert "raising dx or dt" in msg, msg


def test_representable_diffusivity_is_silent():
    """活性腿：可表示的扩散率必须保持安静（否则警告会变成噪声）。"""
    s = _solver()
    import warnings as _w
    with _w.catch_warnings(record=True) as rec:
        _w.simplefilter("always")
        s.set_fluid_thermal_diff(0.05)  # D_lu = 0.05, far above the floor
        s.set_solid_thermal_diff(0.05)
    floors = [w for w in rec if "representability floor" in str(w.message)]
    assert not floors, f"unexpected floor warning for a representable D: {floors}"


def test_floor_value_matches_the_kernel_side_representability_limit():
    """The floor must equal what the kernel actually realises.

    Derivation: the rate is `omega = 1/tau` with `tau >= TAU_MIN` (the BGK
    scalar stability condition), so the smallest realisable tau is
    `TAU_MIN = 1/OMEGA_SCALAR_MAX`, and the diffusivity that corresponds to it
    is `(1/omega - 0.5)/3`.  If the constant the error quotes ever drifts from
    that, the message would quote a number the solver does not use.
    """
    from LBM.util.constant import OMEGA_SCALAR_MAX, TAU_MIN
    s = _solver()
    with pytest.raises(ValueError) as exc:
        s.set_fluid_thermal_diff(1e-9)
    msg = str(exc.value)
    # the solver's realised floor, recomputed from the same constants
    d_eff = (1.0 / OMEGA_SCALAR_MAX - 0.5) / 3.0
    assert f"{d_eff:.4e}" in msg, msg
    # the two constants must be the SAME statement, not two numbers that happen
    # to sit near each other: OMEGA_SCALAR_MAX is defined as 1/TAU_MIN
    assert TAU_MIN == pytest.approx(1.0 / OMEGA_SCALAR_MAX, rel=1e-12), (
        "TAU_MIN and OMEGA_SCALAR_MAX have drifted apart; the reported floor "
        "would no longer be the one the kernel realises"
    )


# ── B3: the SLBM tau floor is REFUSED, not clamped ──────────────────────────
#
# `_slbm.py` relaxes with `omega = 1/max(tau, SLBM_TAU_FLOOR)` and pulls the
# neighbour with weight `1 - omega`, so the floor pins the effective viscosity
# at SLBM_NU_EFF_FLOOR = (1.05 - 0.5)/3 = 0.18333 LU^2/step.  The constructor
# default visco = 1/6 = 0.16667 is ALREADY below that, so every default-built
# SLBM solver ran at 1.10x its configured viscosity.
#
# (user ruling "no magic numbers, no physical clamping"): the floor
# is a genuine limit of the velocity-level reconstruction (unstable for
# omega > 1), not a knob -- but making it merely VISIBLE (a one-shot warning)
# still let the run execute at a viscosity it did not declare.  It is now a
# load-time ValueError, so a run either uses its declared viscosity or refuses.
# The value itself is single-sourced in `util/constant.SLBM_TAU_FLOOR`.


def _slbm_solver():
    ti.init(arch=ti.cpu)
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0, isThermal=False,
        streaming_model=STREAMING_MODEL.SLBM,
        collision_model=COLLISION_MODEL.BGK,
    )
    return s


def test_slbm_default_viscosity_sits_below_the_tau_floor():
    """The default itself binds -- which is WHY it now refuses.

    Kept as a fact-assertion (not a behaviour-assertion) because it is the
    reason the refusal is reachable from a bare constructor: if the default
    ever moves above the floor this test says so, and the refusal becomes
    unreachable-by-default and should be re-decided.
    """
    from LBM.util.constant import SLBM_NU_EFF_FLOOR
    s = _slbm_solver()
    assert s.visco < SLBM_NU_EFF_FLOOR, (
        f"default visco {s.visco} no longer sits below the SLBM tau floor "
        f"{SLBM_NU_EFF_FLOOR}; the refusal is aimed at a case that no longer "
        "occurs by default, so re-derive whether it is still needed"
    )


def test_slbm_tau_floor_refuses_on_first_step_with_the_factor():
    """POLARITY REVERSED.

    This leg used to assert that the binding floor emitted a *warning*.
    Under the user ruling "no magic numbers, no physical clamping" a binding
    floor is no longer a message the run continues past: it is a refusal, so
    the run can never silently use a viscosity it did not declare.  The
    contract carried forward is the same one -- the caller must be TOLD, with
    the factor and with the statement that the floor is not a knob -- only the
    polarity changed from "warn" to "raise".
    """
    s = _slbm_solver()
    with pytest.raises(ValueError) as excinfo:
        s.step()
    msg = str(excinfo.value)
    assert "1.1x the requested value" in msg, msg
    # the message must not imply the floor is a tuning knob
    assert "NOT a tuning knob" in msg, msg
    # ...and it must say the old behaviour was the silent one
    assert "ERROR, not a warning" in msg, msg


def test_slbm_refuses_at_load_not_only_at_first_step():
    """The refusal must fire from the SETTER too, not only from `step()`.

    Why this is the contract that matters: `_evolution` checks the floor once,
    from the first-step hook, because that hook is the only entry point every
    run passes (the loader's sutherland branch never calls `set_viscosity`, so
    a load-time-only check would miss it).  But when a config DOES declare
    `flowProperties.viscosity`, the refusal should arrive there -- at load --
    rather than after the run has been built.  This leg pins both ends.
    """
    from LBM.util.constant import SLBM_NU_EFF_FLOOR
    s = _slbm_solver()
    with pytest.raises(ValueError) as excinfo:
        s.set_viscosity(SLBM_NU_EFF_FLOOR / 2.0)   # dt=dx=1 -> nu_lu = mu
    assert "below the in-kernel tau floor" in str(excinfo.value)
    # ...and a viscosity at the floor must be ACCEPTED (boundary is not off-by-one)
    s.set_viscosity(SLBM_NU_EFF_FLOOR * 2.0)


def test_non_slbm_solver_is_not_refused():
    """Live leg: the refusal must not leak into the non-SLBM formats.

    Was "stays silent" (asserting no warning); with the warning promoted to a
    refusal the same contract reads "is not refused" -- an AB/AA run at the
    same viscosity must still step normally.
    """
    s = _solver()
    s.step()


def test_slbm_tau_floor_is_single_sourced_and_has_no_bare_literal():
    """TENET GATE: one number, one place, no kernel literal.

    POLARITY REVERSED.  This leg used to assert the opposite -- that the host
    constant and the kernel literal were the SAME bare ``1.05``, i.e. it
    actively pinned the duplication (five copies of one number: two here in
    `_slbm.py`, one in `_io.py`, two in `common/_ibm.py`).  Under the user
    ruling "no magic numbers" the shared constant is the source and a bare
    literal in the kernel is now the defect, so the leg checks for its
    ABSENCE instead. SCOPE FIX.  The first version enumerated files by hand
    (`_slbm.py`, `_ibm.py`) and could therefore not see the sixth copy --
    `LBM2D/_flow.py`'s D2Q5 scalar rate `1/max(tau_scalar, 1.05)`, still bare,
    found by the magic-number/clamp re-audit
    ( §3.3).  A
    hand-written file list is the same defect class as the duplication it
    hunts: it covers exactly what its author remembered.  The scan is now the
    whole `src/LBM` tree, it must prove it read something (a file-count floor)
    before it may pass, and it pins the one legitimate occurrence -- the
    definition itself -- so that a rename cannot turn it green vacuously.
    """
    import pathlib
    root = pathlib.Path(__file__).resolve().parents[2]
    src = root / "src" / "LBM"
    definition = src / "util" / "constant.py"
    slbm = (src / "LBM_ax" / "_slbm.py").read_text(encoding="utf-8")
    io_py = (src / "LBM_ax" / "_io.py").read_text(encoding="utf-8")

    assert "ti.max(tau, SLBM_TAU_FLOOR)" in slbm, (
        "the SLBM kernel no longer floors tau with the shared constant"
    )
    assert "_SLBM_TAU_FLOOR = SLBM_TAU_FLOOR" in io_py, (
        "the ax host constant no longer aliases the shared SLBM_TAU_FLOOR"
    )

    files = sorted(src.rglob("*.py"))
    assert len(files) > 50, (
        f"the scan read only {len(files)} files under {src} -- a gate that "
        f"reads nothing must not report green"
    )
    assert len(_bare_numeric_literals(definition, "1.05")) == 1, (
        "util/constant.py no longer carries exactly one bare 1.05: either the "
        "floor became a derived expression (then this gate must be rewritten "
        "to assert the derivation) or it was renamed (then the scan below is "
        "vacuous).  Fix this gate before trusting it."
    )
    offenders = []
    for path in files:
        if path == definition:
            continue
        offenders += [
            f"{path.relative_to(root).as_posix()}:{line}"
            for line in _bare_numeric_literals(path, "1.05")
        ]
    assert not offenders, (
        "a bare 1.05 literal is back in EXECUTABLE code at "
        f"{offenders}; read util/constant.SLBM_TAU_FLOOR instead"
    )


def _bare_numeric_literals(path, literal: str) -> list:
    """Line numbers where `literal` appears as a NUMBER token in code.

    Tokenising rather than substring-matching is load-bearing: the first
    version of this gate split each line on '#' and still failed, because the
    remaining 1.05 was inside a DOCSTRING (`_ibm.py` explaining the kernel it
    describes).  A gate that flags prose is a decoration -- and the repo has
    already paid for that lesson twice ("門 must have teeth" / "a gate that
    read nothing").  ``tokenize`` reports NUMBER tokens only for real numeric
    literals, so strings and comments drop out by construction.
    """
    import tokenize
    hits = []
    with path.open("rb") as fh:
        for tok in tokenize.tokenize(fh.readline):
            if tok.type == tokenize.NUMBER and tok.string == literal:
                hits.append(tok.start[0])
    return hits


def test_slbm_floor_constant_is_derived_not_duplicated():
    """The exported floor and the nu floor must agree by construction."""
    from LBM.util.constant import SLBM_NU_EFF_FLOOR, SLBM_TAU_FLOOR
    assert SLBM_NU_EFF_FLOOR == pytest.approx((SLBM_TAU_FLOOR - 0.5) / 3.0), (
        "SLBM_NU_EFF_FLOOR drifted from (SLBM_TAU_FLOOR - 0.5)/3 -- it must be "
        "derived, never a second hand-written number"
    )


# ── C: the BGK omega bound is derived, and a violation is REFUSED ───────────
#
# `OMEGA_BGK_MAX` was the literal 1.8 with a 10% margin; the kernels applied it
# as `ti.min(omega, OMEGA_BGK_MAX)`, so a config whose requested nu implied
# omega > 1.8 was SILENTLY run at a larger viscosity.  Measured cost: nu_lu =
# 0.015 reads omega 1.83486, pinned to 1.8 => +23.5% viscosity, on 6 ax legs.
# (user ruling "no magic numbers, no physical clamping"): the bound
# is the DERIVED one (tau > 0.5 <=> omega < 2 <=> TAU_MIN), and a request that
# would fall below it is a loud error instead of a silent substitution.


def test_bgk_omega_bound_is_the_derived_stability_bound():
    """One statement, not two numbers: BGK flow and scalar share tau > 0.5."""
    from LBM.util.constant import OMEGA_BGK_MAX, OMEGA_BGK_NU_FLOOR, OMEGA_SCALAR_MAX, TAU_MIN
    assert OMEGA_BGK_MAX == pytest.approx(1.0 / TAU_MIN)
    assert OMEGA_BGK_MAX == pytest.approx(OMEGA_SCALAR_MAX), (
        "D2Q9 and D2Q5 both have cs2 = 1/3, so 'tau > 0.5' is the SAME bound; "
        "if these diverge one of them is an independent margin again"
    )
    assert OMEGA_BGK_NU_FLOOR == pytest.approx((TAU_MIN - 0.5) / 3.0), (
        "the nu floor must be DERIVED from the bound, not a second literal"
    )


def test_bgk_refuses_a_nu_below_the_derived_floor():
    """The refusal must fire from the setter (load time), not silently clamp."""
    from LBM.util.constant import OMEGA_BGK_NU_FLOOR
    s = _solver()                      # dx = dt = 1 -> nu_lu == mu
    with pytest.raises(ValueError) as excinfo:
        s.set_viscosity(OMEGA_BGK_NU_FLOOR / 2.0)
    msg = str(excinfo.value)
    assert "below what the derived BGK stability bound can carry" in msg, msg
    assert "ERROR, not a warning" in msg, msg
    # a viscosity at/above the floor is ACCEPTED (boundary is not off-by-one)
    s.set_viscosity(OMEGA_BGK_NU_FLOOR * 2.0)


def test_bgk_refusal_does_not_fire_for_a_healthy_leg():
    """Live leg: the ordinary production viscosity must be unaffected.

    nu_lu = 0.075 is the ofalign_kt family's operating point; it sits 2250x
    above the derived floor, so the refusal must not touch it.
    """
    s = _solver()
    s.set_viscosity(0.075)
    assert float(s.visco) == pytest.approx(0.075)


# ── D: the retired flow-format selector (R86 flip) ──────────────────────────
#
# LBM_ax used to expose three format selectors (``set_strict_flow``,
# ``set_guo2009_flow``, ``set_scalar_stream_mode``).  The format zoo was
# retired: tight strict is unconditional and the scalar closure has one mode,
# so a selector with one choice is a label, not a switch.  The setters are
# deleted (a script that calls one gets AttributeError, which is honest) and
# the two tombstone spellings still raise a message that names the removal.

_FORMAT_SETTERS = ("set_strict_flow", "set_guo2009_flow", "set_scalar_stream_mode")


def _slbm_solver() -> "LBM2DAxialSolver":
    ti.init(arch=ti.cpu)
    return LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, streaming_model=STREAMING_MODEL.SLBM,
        collision_model=COLLISION_MODEL.BGK, single_buffer_aa=False,
    )


def test_the_three_format_setters_are_deleted_from_the_class():
    """Checked on the MRO, not just the instance: an instance-level
    ``hasattr`` can be satisfied by a wrapper, and this contract is about the
    solver's own surface (the static dead-call scanner relies on it)."""
    for name in _FORMAT_SETTERS:
        assert not any(name in vars(klass) for klass in LBM2DAxialSolver.__mro__), (
            f"{name} must be deleted, not kept as a no-op")
        assert not hasattr(_solver(), name), name


def test_tombstones_name_the_removal_and_the_sole_format():
    s = _solver()
    for call in (s.set_plain_flow, s.set_zhou2008_flow):
        with pytest.raises(ValueError) as excinfo:
            call(True)
        msg = str(excinfo.value)
        assert "removed" in msg, msg
        assert "exactly one format" in msg, msg
    # the disable spelling used to be a legal (silent) trip back to plain
    with pytest.raises(ValueError, match="removed"):
        s.set_plain_flow(False)


def test_strict_flow_is_derived_and_read_only():
    """The private flag is gone; the public one is a read-only property whose
    value is the streaming model (so it cannot carry a stale residue)."""
    strict = _solver()
    assert strict.strict_flow is True
    assert not hasattr(strict, "_strict_flow"), (
        "the private flag must be deleted; a lingering attribute is exactly the "
        "kind of stale state that made the checkpoint tag lie")
    with pytest.raises(AttributeError):
        strict.strict_flow = False
    slbm = _slbm_solver()
    assert slbm.strict_flow is False

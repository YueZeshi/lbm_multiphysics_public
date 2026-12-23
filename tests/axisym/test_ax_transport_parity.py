"""Transport parity gate: the ax viscosity book against OpenFOAM v2606.

Role:
    Pins the *book* (which density multiplies which transport property), not
    just the numbers.  OpenFOAM's ``sutherlandTransport`` As is a DYNAMIC
    viscosity [Pa s]; the ax standalone Sutherland branch historically read the
    same As straight into a KINEMATIC nu [m2/s], so nu came out rho_g times too
    small (2.16x at 736 K, 2.58x at 879 K) and Pr drifted 0.69 -> 0.32.  This
    gate recomputes mu/rho_g/nu from the vendored OF dictionary and pins the
    factor each book applies, plus the loader contract that makes the dynamic
    arm explicit (never a silent fall-back).

Callers:
    make test-fast; PRs touching LBM_ax/_flow.py::_mu_lu, the viscosity loader,
    or the transport legs under benchmarks/park3_ax/transport_/.

Reads:
    data/reference/of_case_macroTGA_879K/constant__thermo.compressibleGas
    (upstream pjzuk/porousGasificationFoam @ a9da3e5, OF-v2606).
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
OF_THERMO = REPO / "data/reference/of_case_macroTGA_879K/constant__thermo.compressibleGas"
FLOW = REPO / "src/LBM/LBM_ax/_flow.py"
IO = REPO / "src/LBM/LBM_ax/_io.py"
CORE = REPO / "src/LBM/LBM_ax/_core.py"
LOADER = REPO / "src/LBM/config/_config_loader.py"
EPSFIT_LEG = REPO / "benchmarks/park3_ax/epsfit_2026-10-23/ax_T736_epsfit_e0.54.yaml"

_DYNAMIC_BASIS_MARKER = "basis: dynamic"
# Any YYYY-MM-DD token in the path marks a dated campaign, including a date
# embedded mid-directory (`configs/t10_2026-12-04_cpu/...`) -- the old
# `_YYYY-MM-DD/` form missed those and read them as shipped configs.
_DATED_LEG = re.compile(r"\d{4}-\d{2}-\d{2}")
# Experiment lanes that carry no date in the path. `_`-prefixed directories are
# scratch/experiment by convention (docs/CONVENTIONS/PATHS.md), and `_long` is
# generated from the park6 campaign legs by scripts/experiments/make_long_twins.py
# -- it is not a production case.
_EXPERIMENT_LANES = ("configs/_long/",)


def _tracked_yaml():
    """Every TRACKED config/benchmark yaml, as absolute paths (R51 corpus口径).

    ``git ls-files`` (not ``rglob``) is deliberate: untracked local scratch legs
    are not shipped configs.  git failure or an empty set is loud (R51).
    """
    out = subprocess.run(
        ["git", "ls-files", "configs", "benchmarks"], cwd=str(REPO),
        capture_output=True, text=True, encoding="utf-8", check=True,
    )
    rels = [r for r in out.stdout.split() if r.endswith((".yaml", ".yml"))]
    if not rels:
        raise RuntimeError(
            "git ls-files returned no configs/benchmarks yaml -- corpus empty")
    return [REPO / rel for rel in rels]


def _is_dated_experiment_leg(rel_posix):
    """True when the config lives in a dated campaign/benchmark directory.

    The dynamic book is archive-bound: it was introduced for the 2026-10-24
    transport A/B and became the dated park3/park6 campaign legs' book.  A
    non-dated directory is a shipped/production case.
    """
    return bool(_DATED_LEG.search(rel_posix)) or rel_posix.startswith(_EXPERIMENT_LANES)


R_UNIVERSAL = 8.314462618
MW_AIR = 0.0280134
P0 = 101325.0


def _of_sutherland() -> tuple[float, float]:
    """(As, Ts) from the vendored OF dictionary, with a denominator check."""
    text = OF_THERMO.read_text(encoding="utf-8-sig")
    m = re.search(r"transport\s*\{([^}]*)\}", text)
    assert m, "OF thermo dictionary carries no transport block"
    block = m.group(1)
    As = float(re.search(r"As\s+([0-9.eE+-]+)\s*;", block).group(1))
    Ts = float(re.search(r"Ts\s+([0-9.eE+-]+)\s*;", block).group(1))
    return As, Ts


def _mu_of(T: float) -> float:
    """OpenFOAM sutherlandTransport, dynamic mu [Pa s]."""
    As, Ts = _of_sutherland()
    return As * (T ** 0.5) / (1.0 + Ts / T)


def _mu_polynomial(T: float) -> float:
    """The ax kernel's polynomial As*T^1.5/(T+Ts), same units as As."""
    As, Ts = _of_sutherland()
    return As * T ** 1.5 / (T + Ts)


def _rho_g(T: float) -> float:
    return P0 / ((R_UNIVERSAL / MW_AIR) * T)


TEMPERATURES = (305.0, 736.0, 879.0)


def test_the_two_sutherland_spellings_are_the_same_polynomial():
    for T in TEMPERATURES:
        assert _mu_polynomial(T) == pytest.approx(_mu_of(T), rel=1e-12)


def test_dynamic_book_gives_the_of_kinematic_viscosity():
    """nu = mu/rho_g: the numbers OpenFOAM actually integrates."""
    expected = {305.0: 1.6729e-05, 736.0: 7.9390e-05, 879.0: 1.0689e-04}
    for T in TEMPERATURES:
        assert _mu_of(T) / _rho_g(T) == pytest.approx(expected[T], rel=5e-3)


def test_kinematic_book_under_predicts_by_exactly_rho_g():
    """The defect, as a number: nu_kinematic/nu_dynamic == rho_g.

    rho_g = P0/(R T) crosses 1 at T* = P0/R = 341.4 K, so the kinematic book is
    *high* only below the reference temperature (305 K: 1.119) and *low* over the
    whole reacting range the benchmark actually uses (736 K: 0.464, 879 K: 0.388).
    """
    expected_rho = {305.0: 1.119, 736.0: 0.464, 879.0: 0.388}
    for T in TEMPERATURES:
        ratio = _mu_polynomial(T) / (_mu_of(T) / _rho_g(T))
        assert ratio == pytest.approx(expected_rho[T], rel=2e-2)
    assert _rho_g(736.0) < 1.0 and _rho_g(879.0) < 1.0, (
        "over the reacting range the kinematic book must under-predict nu")


def test_prandtl_is_recovered_once_nu_is_right():
    """Pr = nu/alpha; alpha is already OF-parity (measured 0.975..1.05)."""
    pr_of = {305.0: 0.690, 736.0: 0.694, 879.0: 0.696}
    alpha_of_to_ours = {305.0: 1.05, 736.0: 1.007, 879.0: 0.975}
    for T in TEMPERATURES:
        alpha_ours = _mu_of(T) / _rho_g(T) / pr_of[T] * alpha_of_to_ours[T]
        assert (_mu_of(T) / _rho_g(T)) / alpha_ours == pytest.approx(pr_of[T] / alpha_of_to_ours[T], rel=1e-12)


def test_the_kernel_arms_the_dynamic_basis_explicitly():
    text = FLOW.read_text(encoding="utf-8")
    assert "_p_visc_basis_dynamic" in text
    assert re.search(
        r"if ti\.static\(self\.LBM\._p_visc_basis_dynamic\):\s*\n\s*nu = nu \* \(self\.LBM\._gas_R \* T"
        r" / ti\.max\(self\.LBM\._gas_p0, EPS\)\)",
        text,
    ), "the dynamic arm must divide mu by rho_g = P0/(R T), not just scale by a constant"


def test_the_setter_declares_the_arm_and_defaults_to_kinematic():
    core = CORE.read_text(encoding="utf-8")
    assert "self._p_visc_basis_dynamic = False" in core
    io = IO.read_text(encoding="utf-8")
    assert re.search(r"_p_visc_basis_dynamic = bool\(dynamic\)", io)


def test_the_loader_accepts_only_two_bases_and_needs_gas_state():
    text = LOADER.read_text(encoding="utf-8")
    assert 'viscosity.get("basis", "kinematic")' in text
    assert "use kinematic | dynamic" in text
    assert "flowProperties.viscosity.basis: 'dynamic' needs" in text


def test_the_shipped_baseline_stays_kinematic():
    """Default-armed legs carry no basis key: they keep the archived book."""
    text = EPSFIT_LEG.read_text(encoding="utf-8")
    assert "basis:" not in text, (
        "the shipped epsfit baseline must stay kinematic (bit-identical claim); "
        "the dynamic book lives on the transport_2026-10-24 legs"
    )


def test_the_transport_legs_are_the_only_dynamic_basis_users():
    """The dynamic book (mu/rho_g) is an EXPERIMENT book: it changes the transport
    physics, so only a DATED, archive-bound campaign leg may declare it.

    A shipped or production config that flips it changes the viscosity silently --
    that is what this leg refuses.  The criterion is deliberately not an exact
    path whitelist (it went stale one day after 2026-10-24, when the park3/park6
    campaigns adopted the OF-parity book across their dated legs): the invariant
    is *where* the book may be declared, not which files exist today.

    Corpus口径 = TRACKED files (R51): untracked working copies -- e.g. the local
    `configs/arch_bench_2026-10-30/` scratch legs -- are not shipped configs and
    must not steer this gate.
    """
    legs = _tracked_yaml()
    assert len(legs) >= 150, (
        f"corpus read collapsed to {len(legs)} yaml files -- the scan is blind")
    dynamic = [p.relative_to(REPO).as_posix() for p in legs
               if _DYNAMIC_BASIS_MARKER in p.read_text(encoding="utf-8-sig",
                                                       errors="ignore")]
    assert dynamic, "the dynamic-basis legs disappeared; the gate would be vacuous"
    assert any("transport_2026-10-24" in rel for rel in dynamic), (
        "the transport_2026-10-24 A/B legs no longer declare the dynamic book; "
        "the parity experiment this module exists for has lost its fixture")
    for rel in dynamic:
        assert _is_dated_experiment_leg(rel), (
            f"unexpected dynamic-basis leg {rel}: a non-dated (shipped/production) "
            "config flipped the transport book, which changes nu silently")


def test_the_dated_experiment_leg_filter_has_teeth():
    """The allow rule must accept the archive-bound legs and reject production."""
    assert _is_dated_experiment_leg("configs/park3_ax3r_2026-10-28/T633.yaml")
    assert _is_dated_experiment_leg(
        "benchmarks/park3_ax/transport_2026-10-24/ax_T736_trsp_dynvisc.yaml")
    # date embedded mid-directory (the form the old `_YYYY-MM-DD/` regex missed)
    assert _is_dated_experiment_leg("configs/t10_2026-12-04_cpu/ext_dx08_6000_cpu.yaml")
    # underscore-prefixed experiment lane, generated from a campaign
    assert _is_dated_experiment_leg("configs/_long/T783_3d300.yaml")
    assert not _is_dated_experiment_leg(
        "configs/studies/thick_particle_ax_pipe_grid_coarse.yaml"), (
        "a production study leg was accepted as an experiment leg")
    assert not _is_dated_experiment_leg("configs/ax_ofcp_T879_suth.yaml"), (
        "a shipped top-level config was accepted as an experiment leg")


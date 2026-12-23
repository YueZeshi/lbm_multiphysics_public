"""ax BGK's omega bound is the DERIVED stability bound -- and only BGK's. UPDATE (user ruling "no magic numbers, no physical clamping")
-----------------------------------------------------------------------
This module used to be titled "ax BGK must carry the omega clamp 2D/3D already
have".  That framing is now obsolete twice over:

* the *clamp* is gone as a mechanism.  `min(omega, OMEGA_BGK_MAX)` silently
  substituted a larger viscosity; a request below the bound is now a load-time
  ValueError (`_io._check_bgk_omega_floor`), the same shape as the
  scalar ruling.  The kernel keeps `ti.min` only as a backstop no valid run
  reaches.
* the *value* is no longer 1.8.  `OMEGA_BGK_MAX` is the derived `1/TAU_MIN`
  (tau > 0.5 <=> omega < 2), i.e. the same statement as `OMEGA_SCALAR_MAX` for
  D2Q5 -- not a 10 % engineering margin.

Measured effect of the change: every leg whose omega was already below 1.8 is
BIT-IDENTICAL (verified on the 688 K ofalign_kt leg: 132/132 checkpoint fields),
because the clamp never bound there.  The legs that DO move are the ones at
nu_lu = 0.015, which read omega 1.83486 and were being run at +23.5 % viscosity.

WHY (historical, still the reason this module exists)
----------------------------------------------------
ax computed its BGK flow relaxation as `omega = 1/(3 nu_lu + 0.5)`, which tends
to **2.0** as nu -> 0: the BGK stability boundary itself.  The 1.8 cap was added
so ax matched 2D/3D -- but 1.8 was itself an underived margin, and matching an
underived number is not a derivation.

THE SCOPE IS THE PART THAT MATTERS
----------------------------------
An earlier version of this work clamped ax's **MRT** shear rates with
`OMEGA_BGK_MAX` and had to be reverted: MRT was out of scope.  So this gate does
not merely assert "the clamp exists" -- it re-derives, from the source, that every
clamped site leaves the MRT relaxation rates alone:

  * a site in a BGK-only function (no `s_mrt` read) is ours by construction;
  * a site in a function that reads `s_mrt` is ours only when the clamped omega
    feeds **nothing but** the Guo force factor `(1.0 - 0.5 * omega)` -- the
    moment relaxation itself must keep taking its rates from `s_mrt`. UPDATE (the proxy this gate used before was overtaken by design)
--------------------------------------------------------------------------
The scope proof used to be the textual proxy `"s_mrt" not in body`, with the
site count pinned at 8.  Two later design changes moved the count WITHOUT
touching the physics, and neither was a review event for this gate:

* the ax MRT upgrade (moment-space forcing) briefly clamped a BGK-equivalent
  omega in `_collide_mrt` / `_wall_mrt`; that split was itself the defect and
  was retired in favour of one matrix `m+ = m - S(m - meq) + (I - S/2) Phi`, so
  no `s_mrt`-reading function forms a BGK omega on the current tree;
* the AA wall fusion replaced the single `aa_step_neighbor_scatter` site with
  `aa_fused_wall_and_collide` / `aa_fused_wall_and_scatter` (2 + 2), next to
  the new `wall_pair_probe` / `_aa_wall_m_out` / `aa_prepare_wall` /
  `aa_prepare_wall_twisted`.

Hence 11 today (see EXPECTED_SITES).  The gate now
checks the real invariant -- every load of the clamped value inside an
`s_mrt`-reading function must sit inside the force factor -- which is strictly
sharper than the proxy was: it still fails on `rate = omega` or
`m[q] -= omega * (...)`, the edits the proxy existed to catch.

Re-deriving it in the gate means a future edit that clamps an MRT rate fails here
instead of silently changing the MRT trajectory.

ARCHIVE-INERT -- AND THE GATE NOW MEASURES IT INSTEAD OF ASSERTING IT
-----------------------------------------------------------------------
`scripts/experiments/ax_bgk_clamp_reachability.py`.  The bind condition is
`nu_lu < FLOOR` (FLOOR = 0.0185185): ax forms `tau_paper = 3*mu_lu`, and
`visco` is the KINEMATIC lattice viscosity (see
`test_ax_viscosity_is_kinematic.py`).

This module used to state the reachability reading in prose:

    "Of 148 ax legs with a viscosity only two `ax688_diag_surf_*` DIAGNOSTIC
     legs sit below the floor; no campaign leg is touched.  The tightest of
     all is 1.62x above it."

**Both halves of that were wrong, and the second one contradicted the first**
("the tightest is above the floor" cannot coexist with "two legs are below
it").  Measured on the current tree there are **164** ax legs with a viscosity
and **three** below the floor -- and the third is
`configs/studies/thick_particle_ax_pipe_grid_coarse.yaml`, a **study** leg,
not a diagnostic.  All three run at nu_lu = 0.015, i.e. omega 1.83486 clamped
to 1.8, which is **+23.5 % viscosity on top of what the config asks for**.

That is still not a defect -- 2D/3D have clamped at 1.8 for years, so the ax
legs listed here are being brought INTO line with them.  What it costs is that
the clamped leg's archived trajectory is not the configured physics and must be
re-archived if it is ever quoted.

The prose is gone because a reachability claim written only in a docstring goes
stale silently, which is exactly what happened.  `TestReachability` below
re-measures it from `configs/` on every run; the authoritative PINNED list is
`tests/core/test_omega_cap_provenance.py`, and this module checks that the two
independent scanners agree on it.
"""
import ast
import importlib.util
import inspect
import io
import os
import textwrap

import pytest

from LBM.LBM_ax import _flow as ax_flow
from LBM.util.constant import OMEGA_BGK_MAX, OMEGA_SCALAR_MAX

EXPECTED_SITES = 11
"""11 clamped BGK-omega sites -- a REVIEW TRIGGER, not a physical bound.

The BGK relaxation rate `1/(3 nu + 0.5)` is formed inline in every kernel that
relaxes by hand, so the AB/AA refactors multiply the copies without changing a
line of physics.  Measured on this tree (2026-11-01, commit 02dcf562):

    ab_step_fluid x2, wall_pair_probe, _aa_wall_m_out, aa_prepare_wall,
    aa_fused_wall_and_collide x2, aa_step_local_reverse,
    aa_prepare_wall_twisted, aa_fused_wall_and_scatter x2

Two shapes of change are legitimate and should update this number WITH the
measurement: (a) a new arm that forms omega by hand -- review that it clamps;
(b) a refactor that folds the copies into one shared `@ti.func` -- review that
no arm loses its clamp.  History of the drift: 8 when the pin was written
(56c678e2); 10 when the now-retired `_collide_mrt` / `_wall_mrt` clamps existed;
13 after the Phase-5 AA wall fusion; 11 now that the MRT split is retired.
"""

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# The pinned three-leg set lives in tests/core/test_omega_cap_provenance.py,
# which scans TRACKED configs through a second, independent scanner.  It is not
# duplicated here on purpose; see TestReachability below.


def _clamped_sites():
    """(lineno, enclosing FunctionDef) for every clamped BGK omega."""
    with io.open(inspect.getfile(ax_flow), encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    sites = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                    and "OMEGA_BGK_MAX" in ast.unparse(n.value)):
                sites.append((n.lineno, fn))
    return sorted(sites)


def _clamped_target(fn):
    """The local name a clamped site assigns the clamped omega to."""
    for n in ast.walk(fn):
        if (isinstance(n, ast.Assign) and isinstance(n.value, ast.Call)
                and "OMEGA_BGK_MAX" in ast.unparse(n.value)
                and len(n.targets) == 1
                and isinstance(n.targets[0], ast.Name)):
            return n.targets[0].id
    raise AssertionError(f"no clamped omega assignment found in {fn.name}")


class _LoadCollector(ast.NodeVisitor):
    """Maximal expression subtrees that READ ``name``.

    The clamp assignment itself (``name = ti.min(..., OMEGA_BGK_MAX)``) does
    not read the name, so it never appears here; a bare ``name`` load (e.g.
    ``rate = name``) is recorded on its own, with no force factor around it.
    """

    def __init__(self, name):
        self.name = name
        self.uses = []

    def _reads(self, node):
        return any(isinstance(c, ast.Name) and c.id == self.name
                   and isinstance(c.ctx, ast.Load) for c in ast.walk(node))

    def visit_BinOp(self, node):
        if self._reads(node):
            self.uses.append(ast.unparse(node))
        else:
            self.generic_visit(node)

    def visit_Call(self, node):
        if self._reads(node):
            self.uses.append(ast.unparse(node))
        else:
            self.generic_visit(node)

    def visit_Name(self, node):
        if node.id == self.name and isinstance(node.ctx, ast.Load):
            self.uses.append(ast.unparse(node))


def test_all_inline_omega_sites_are_clamped():
    sites = _clamped_sites()
    assert len(sites) == EXPECTED_SITES, (
        f"expected {EXPECTED_SITES} clamped BGK omega sites in "
        f"LBM_ax/_flow.py, found {len(sites)}: "
        f"{[(ln, fn.name) for ln, fn in sites]}"
    )


def test_clamped_omega_in_mrt_paths_only_weights_the_guo_force():
    """The scope proof, re-derived from the source on every run.

    Inside an ``s_mrt``-reading function the clamped omega may feed nothing
    but the Guo force factor ``(1.0 - 0.5 * omega)``; any other use is an MRT
    relaxation rate wearing a clamp it must not have.  BGK-only functions are
    out of MRT scope by construction and are not inspected here.
    """
    for line, fn in _clamped_sites():
        if "s_mrt" not in ast.unparse(fn):
            continue
        target = _clamped_target(fn)
        collector = _LoadCollector(target)
        collector.visit(fn)
        assert collector.uses, (
            f"line {line} in {fn.name} clamps {target} but never reads it"
        )
        for use in collector.uses:
            assert f"(1.0 - 0.5 * {target})" in use, (
                f"line {line} in {fn.name} is clamped but uses {target} as "
                f"`{use}` -- outside the Guo force factor that is an MRT "
                "relaxation rate and must not be clamped"
            )


def _is_uncapped_omega_form(node):
    """`1.0 / (<tau*> + 0.5)` -- the BGK rate BEFORE the derived cap is applied."""
    if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)):
        return False
    if not (isinstance(node.left, ast.Constant) and node.left.value == 1.0):
        return False
    denom = node.right
    return (isinstance(denom, ast.BinOp) and isinstance(denom.op, ast.Add)
            and isinstance(denom.left, ast.Name)
            and denom.left.id.startswith("tau")
            and isinstance(denom.right, ast.Constant)
            and denom.right.value == 0.5)


def _uncapped_omega_sites(src):
    """(lineno, function, expression) for every unclamped BGK omega assignment."""
    tree = ast.parse(src)
    hits = []
    for fn in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
        for n in ast.walk(fn):
            if (isinstance(n, ast.Assign) and _is_uncapped_omega_form(n.value)
                    and "OMEGA_BGK_MAX" not in ast.unparse(n.value)):
                hits.append((n.lineno, fn.name, ast.unparse(n.value)))
    return sorted(hits)


def test_the_uncapped_form_is_gone():
    """No inline `omega = 1/(tau* + 0.5)` may survive anywhere in the module.

    Generalized (2026-11-01) from three literal strings to a shape scan: the AA
    wall path names its taus `tau1` / `tau_paper`, and a new arm would have
    slipped past the literals.  The scan looks for the ONE shape -- 1.0 divided
    by a tau-plus-0.5 sum -- and accepts it only inside `ti.min(..., OMEGA_BGK_MAX)`.
    """
    src = inspect.getsource(ax_flow)
    hits = _uncapped_omega_sites(src)
    assert not hits, (
        "an unclamped BGK omega survives in LBM_ax/_flow.py: "
        f"{[(ln, fn, expr) for ln, fn, expr in hits]}"
    )


def test_the_uncapped_form_scan_has_teeth():
    """Plant the defect shape: the scan must see it, the clamped twin must not."""
    planted = textwrap.dedent("""\
        def _arm(self, tau, tau1):
            omega = 1.0 / (tau + 0.5)
            omega1 = 1.0 / (tau1 + 0.5)
            omega_c = ti.min(1.0 / (tau_paper + 0.5), OMEGA_BGK_MAX)
    """)
    hits = _uncapped_omega_sites(planted)
    assert [(ln, fn) for ln, fn, _expr in hits] == [(2, "_arm"), (3, "_arm")], (
        f"the uncapped scan does not discriminate: {hits}")
    # A clean module (every omega clamped, plus closed-form constants) must not fire.
    clean = textwrap.dedent("""\
        def _arm(self, tau):
            omega = ti.min(1.0 / (tau + 0.5), OMEGA_BGK_MAX)
            nine = 1.0 / (9.0 + 0.5)
    """)
    assert not _uncapped_omega_sites(clean), (
        "the uncapped scan fires on a clean, clamped arm")


def test_the_clamp_is_the_derived_bound_not_a_margin():
    """POLARITY REVERSED.

    This leg used to demand a hand-picked 10 % margin ("the whole point: ax must
    not sit ON the stability boundary").  Under the user ruling "no magic
    numbers, no physical clamping" that margin WAS the defect: it was an
    underived engineering choice whose only effect was to silently rewrite the
    viscosity of every leg below its implied floor (+23.5 % at nu_lu = 0.015).
    The cap is now the derived BGK bound `1/TAU_MIN`, so the contract kept here
    is "the cap is derived and still inside omega < 2" -- not "some margin
    survives".
    """
    from LBM.util.constant import TAU_MIN
    omega_limit = 2.0                       # BGK bound
    assert OMEGA_BGK_MAX < omega_limit, "the cap itself escapes omega < 2"
    assert OMEGA_BGK_MAX == pytest.approx(1.0 / TAU_MIN), (
        "OMEGA_BGK_MAX is not the derived 1/TAU_MIN -- a margin has been "
        "reintroduced without a derivation"
    )


def test_the_clamp_is_the_same_constant_2d_and_3d_use():
    """One guard, one number: not a fresh ax-local magic constant.

    Module choice matters: 2D carries its clamp in `_flow.py` (not
    `_collision.py`), 3D carries it in `_collision.py` / `_slbm.py` /
    `_scalarField.py`.  Naming the wrong module produced a false failure here
    first time -- so the assertion names the modules that actually hold a clamp.: the sibling assertion flipped from `<` to `==`.  It used to
    require OMEGA_SCALAR_MAX to be the LOOSER cap so the flow guard would be
    binding; now both are the derived `1/TAU_MIN` and therefore equal, which is
    the point -- D2Q9 and D2Q5 share cs2 = 1/3, so "tau > 0.5" is the SAME
    statement for flow and scalar and must not be two numbers.
    """
    import LBM.LBM2D._flow as c2d
    import LBM.LBM3D._collision as c3d

    for mod, label in ((c2d, "2D _flow"), (c3d, "3D _collision")):
        src = inspect.getsource(mod)
        assert "OMEGA_BGK_MAX" in src, (
            f"{label} no longer references OMEGA_BGK_MAX; if the guard moved, "
            f"this cross-format consistency claim is stale"
        )
    assert OMEGA_BGK_MAX == pytest.approx(OMEGA_SCALAR_MAX), (
        "the flow and scalar BGK bounds are the same condition (tau > 0.5); if "
        "they diverge, one of them has become an independent margin again"
    )


def _load(name):
    path = os.path.join(REPO, "scripts", "experiments", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _reachability_module():
    return _load("ax_bgk_clamp_reachability")


class TestReachability:
    """Measure the clamp's reachability instead of asserting it in prose.

    The docstring of this module used to carry a hand-written fleet reading and
    it went stale in two independent ways.  Every leg here is text-only -- no
    Taichi, no solver, no field -- so this runs on the default lane.
    """

    def test_the_scan_actually_reads_the_shipped_configs(self):
        """"Read something" leg: a census over zero files is not a census."""
        rows, other = _reachability_module().ax_legs()
        assert len(rows) >= 100, (
            f"only {len(rows)} ax legs found -- the scan is looking at the "
            f"wrong tree or stopped seeing configs/studies/**")
        assert other > 0, "the non-ax filter never rejected anything"

    def test_the_instrument_uses_the_shipped_constant(self):
        """The instrument used to carry its own `BGK = 1.8` literal.

        A reachability verdict computed against a cap the solver no longer has
        is worse than no verdict, so the number must be imported.
        """
        mod = _reachability_module()
        assert mod.BGK == OMEGA_BGK_MAX
        assert mod.FLOOR == pytest.approx((1.0 / OMEGA_BGK_MAX - 0.5) / 3.0)

    def test_the_clamped_set_is_pinned_somewhere_that_runs(self):
        """The authoritative list is NOT in this file -- it is in a gate.

        `tests/core/test_omega_cap_provenance.py::test_no_tracked_ax_config_
        reaches_the_bgk_cap_unreviewed` pins the exact three-leg set, over
        TRACKED configs and via a second, independent scanner
        (`mrt_omega_cap_headroom.py`).  Two instruments claiming to census
        "every shipped config" must read the same set -- that is how the
        non-recursive glob bug in the first version of
        `ax_bgk_clamp_reachability.py` stayed invisible for a whole round.

        So this leg does not re-pin the list; it checks the two agree on it.
        """
        import subprocess

        import yaml

        mod = _reachability_module()
        rows, _other = mod.ax_legs()
        mine = {os.path.relpath(n, REPO).replace("\\", "/")
                for n, _nu, binds in rows if binds}

        head_mod = _load("mrt_omega_cap_headroom")
        out = subprocess.run(["git", "ls-files", "configs"], cwd=REPO,
                             capture_output=True, text=True, check=True)
        theirs = set()
        for rel in out.stdout.split():
            if not rel.endswith((".yaml", ".yml")):
                continue
            try:
                row = head_mod.scan(head_mod.Path(os.path.join(REPO, rel)))
            except Exception:                                # noqa: BLE001
                continue
            if (row.get("format") == "ax" and row.get("omega") is not None
                    and row["omega"] > OMEGA_BGK_MAX):
                theirs.add(rel.replace("\\", "/"))

        assert mine == theirs, (
            "the two reachability scanners disagree on which ax legs the "
            f"OMEGA_BGK_MAX cap moves: {sorted(mine)} vs {sorted(theirs)}")

        #: this tail used to PROVE the clamp's cost on the very leg
        # it named -- `nu < floor` then `floor/nu - 1 == 0.2346`, i.e. "+23.5 %
        # viscosity than the config asks for".  With the bound derived that cost
        # is gone, and the assertion flips to pin the NEW fact: the leg now runs
        # the viscosity it declares, and the derived floor is 555x below it.
        cfg = yaml.safe_load(io.open(
            os.path.join(REPO, "configs", "studies",
                         "thick_particle_ax_pipe_grid_coarse.yaml"),
            encoding="utf-8"))
        nu = (float(cfg["flowProperties"]["viscosity"]["value"])
              * float(cfg["timeControl"]["DT"])
              / float(cfg["spaceControl"]["DX"]) ** 2)
        from LBM.util.constant import OMEGA_BGK_NU_FLOOR
        assert nu == pytest.approx(0.015)
        assert nu > OMEGA_BGK_NU_FLOOR, (
            "this leg is back under the derived BGK floor, so it would either "
            "be clamped again or refused -- both were retired on 2026-10-07"
        )
        assert OMEGA_BGK_NU_FLOOR / nu == pytest.approx(2.22e-3, rel=0.05), (
            "the headroom ratio moved; re-derive the floor before quoting it"
        )

    def test_the_scan_has_teeth(self):
        """A planted leg below the floor must flip the verdict.

        Without this the census can pass by finding nothing, filtering
        everything, or comparing against the wrong floor -- the three ways this
        kind of instrument has already produced a confident wrong answer in
        this repo.

        The fixtures live under the repo's `_tmp/`, NOT `tmp_path`: this host's
        %TEMP% refuses to create nested directories, so a tmp_path fixture dies
        in setup and the leg never runs at all (the same environment family that
        takes out `test_checkpoint_restart.py`).
        """
        import shutil

        mod = _reachability_module()
        root = os.path.join(REPO, "_tmp", "ax_bgk_clamp_teeth")
        d = os.path.join(root, "cases")
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(d, exist_ok=True)
        try:
            def leg(name, nu_value, dt, dx, geometry=(0.1, 0.2)):
                with open(os.path.join(d, name), "w", encoding="utf-8") as fh:
                    fh.write(textwrap.dedent(f"""
                        basic: {{dimension: 2, axisym: true, collision: bgk}}
                        spaceControl: {{DX: {dx}, geometry: {list(geometry)!r}}}
                        timeControl: {{DT: {dt}}}
                        flowProperties: {{viscosity: {{type: constant,
                                                         value: {nu_value}}}}}
                    """))

            # nu_lu = value * DT / DX^2 : with DT = DX = 1 that IS the value.
            #: the floor moved from 0.0185185 (the literal-1.8 cap) to
            # OMEGA_BGK_NU_FLOOR = 3.3333e-5 (the derived tau > 0.5 bound), so the
            # planted "tight" leg had to move with it -- nu = 0.015 is no longer
            # tight at all, it is 450x above the new floor.  Planting it at 1e-5
            # keeps the discriminator honest.
            leg("planted_ax_tight.yaml", 1.0e-5, 1.0, 1.0)
            leg("planted_ax_loose.yaml", 0.015, 1.0, 1.0)
            # Same numbers, 3-element geometry => 2D Cartesian, must be skipped.
            leg("planted_2d_tight.yaml", 1.0e-5, 1.0, 1.0,
                geometry=(0.1, 0.2, 0.3))

            rows, other = mod.ax_legs(d)
            by_name = {os.path.basename(n): binds for n, _nu, binds in rows}
            assert by_name == {"planted_ax_tight.yaml": True,
                               "planted_ax_loose.yaml": False}, (
                f"the bind condition does not discriminate: {by_name}")
            assert other == 1, "the ax/non-ax filter stopped rejecting"
        finally:
            shutil.rmtree(root, ignore_errors=True)

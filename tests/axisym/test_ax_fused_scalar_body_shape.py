"""Regression guard for the fused scalar-source kernel shape in LBM_ax. (gitee-sync hotfix): the gitee/develop perf refactor (43e83753,
"CPU-GPU performance optimizations") fused the ax scalar-source step into
``_fused_scalar_body`` and routed the three public entries
(``reset_and_step_ab_scalar_sources`` / ``step_ab_scalar_sources`` /
``reset_scalar_G``) through it -- but marked the shared body a
``@ti.kernel`` too.  Taichi forbids nested kernels, so every ax solver with
scalars died at COMPILE time (TaichiSyntaxError "Kernels cannot call other
kernels") the moment any of the three entries was first launched -- 10 ax
test modules failed on the merged tree (substep cache, setter contract,
evolution refresh, config path, temperature mapping, ...), all with the same
traceback at ``_step_sources.py`` line 803.

The fix demoted the shared body to ``@ti.func``: it is inlined into each
entry kernel at compile time (same fusion, zero call overhead), and the
async-stream / fusion-optimizer registrations -- which reference the three
PUBLIC names -- keep working unchanged.

These gates pin the shape:

* the shared body is a ``@ti.func`` (the demotion itself);
* the two *registered* public entries -- ``step_ab_scalar_sources`` and
  ``reset_scalar_G`` -- stay ``@ti.kernel`` (async_stream_manager registers
  them as kernel streams; kernel_fusion_optimizer lists them in a fusion
  group -- both by name);
* ``reset_and_step_ab_scalar_sources`` is a HOST method that launches those
  two in sequence, and never one pass.  The clear and the scatter must not
  share a parallel loop: the scatter pushes into the NEIGHBOUR's G_comp, so a
  concurrent clear of the destination wipes populations that were already
  pushed (Taichi has no in-loop barrier).  The Phase-5 fusion (2c82c691) ran
  them together and silently dropped 1/6 of Sum(H) per step -- measured 2/3
  retained at an interior fluid cell and 5/6 on the axis row -- which drove
  every ax temperature field to the Trange floor.  This entry is registered
  nowhere, so demoting it is inert for both registries;
* the body only calls ``@ti.func`` helpers, which is what makes the
  demotion legal -- and what a future "just call the kernel here" edit would
  break;
* the loop locals (r / u / rho / t_phys) stay at the ndrange loop top, and
  the chemistry section stays inside the ``if not do_process:`` guard --
  the refactor broke both, and the compile died on the resulting
  ``TaichiNameError`` (a second crash the nested-kernel error had masked);
* ``reset_scalar_G`` stays reset-only (``do_process=True``) while
  ``step_ab_scalar_sources`` runs the body with ``reset=False`` -- a
  processing entry that clears as well would reintroduce the race., three more gates, all mutation-proven by
``scripts/experiments/_mutate_fused_gate.py``:

* no call site anywhere in the module may pair ``reset=True`` with
  ``do_process=False`` -- the named-entry gate only polices the two known
  entries, so a THIRD entry added later would slip past it;
* a constant ``*G_comp`` clear inside the body is legal ONLY under
  ``if ti.static(reset):`` -- this is the local form of the race gate
  (gitee's ``7e58f19a`` solved the same race with a separate
  ``_zero_scalar_G`` kernel; this tree compiles the clear away instead, so
  the gate is what keeps it honest);
* every ``TS_*`` touch in the body stays inside
  ``if ti.static(self.LBM.temperature):`` -- gitee ``2545d690`` found the
  Phase-5 fusion had dropped the arm out of that gate, which made
  ``isThermal=False`` chemistry legs compile an arm that has no
  ``TS_g_comp`` field to read.

The gates are pure AST checks on ``LBM_ax/_step_sources.py``: no Taichi
compilation, no fixture, sub-second.  The behavioural half of the proof is
the 10 previously-failing ax modules themselves (they pass again on the
fixed tree, and fail on the broken one with the nested-kernel error).
"""
import ast
import inspect
import io

import taichi as ti

from LBM.LBM_ax import _step_sources

_SRC = io.open(inspect.getfile(_step_sources), encoding="utf-8").read()
_TREE = ast.parse(_SRC)

# Registered by name as kernels (async_stream_manager / kernel_fusion_optimizer).
_KERNEL_ENTRIES = (
    "step_ab_scalar_sources",
    "reset_scalar_G",
)
# Host orchestration: two launches, never one (see the module docstring).
_HOST_ENTRY = "reset_and_step_ab_scalar_sources"
# Every public name, for the shadowing gate.
_ENTRIES = (_HOST_ENTRY,) + _KERNEL_ENTRIES
_BODY = "_fused_scalar_body"


def _methods():
    """name -> (FunctionDef, decorator sources) for every method in the file."""
    out = {}
    for cls in [n for n in ast.walk(_TREE) if isinstance(n, ast.ClassDef)]:
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef):
                out[fn.name] = (fn, [ast.unparse(d) for d in fn.decorator_list])
    return out


def _funcs_only(name):
    """Decorator sources of `name`, asserting the method exists first."""
    methods = _methods()
    assert name in methods, f"{name} missing from LBM_ax/_step_sources.py"
    return methods[name][1]


def _parent_map(root):
    """child -> parent for every node under `root`.

    Needed by the gate-nesting checks: an `ast.Assign` does not know which
    `if` block encloses it, and whether a G_comp clear is behind
    `if ti.static(reset):` is exactly the question the race gate asks.
    """
    out = {}
    for node in ast.walk(root):
        for child in ast.iter_child_nodes(node):
            out[child] = node
    return out


def _inside_gate(node, parents, test_src):
    """True if `node` sits inside an `if <test_src>:` block, at any depth."""
    cur = parents.get(node)
    while cur is not None:
        if isinstance(cur, ast.If) and ast.unparse(cur.test) == test_src:
            return True
        cur = parents.get(cur)
    return False


def test_shared_scalar_body_is_a_func_not_a_kernel():
    """The demotion itself: a kernel here is the nested-kernel crash."""
    decs = _funcs_only(_BODY)
    assert "ti.func" in decs, (
        f"{_BODY} must be a @ti.func (inlined into the entry kernels); "
        f"found decorators {decs}.  A @ti.kernel here makes the three "
        f"entries call a kernel from inside a kernel -> TaichiSyntaxError."
    )
    assert "ti.kernel" not in decs


def test_registered_entries_stay_kernels():
    """async_stream_manager / kernel_fusion_optimizer reference these two
    names as kernels; demoting them would silently break stream
    registration."""
    for name in _KERNEL_ENTRIES:
        decs = _funcs_only(name)
        assert "ti.kernel" in decs, (
            f"{name} must stay a @ti.kernel (registered by name in "
            f"async_stream_manager._register_kernel_stream and listed in "
            f"kernel_fusion_optimizer's fusion group); found {decs}"
        )


def test_clear_and_scatter_are_never_in_the_same_launch():
    """The race the Phase-5 fusion introduced, pinned.

    ``reset_and_step_ab_scalar_sources`` must be a HOST method launching
    ``reset_scalar_G`` then ``step_ab_scalar_sources``; the processing entry
    must NOT clear (``reset=False``) and the clear entry must NOT process
    (``do_process=True``).  Teeth: the pre-fix tree fails every leg -- the
    entry was a @ti.kernel whose body cleared AND scattered inside one
    ``ti.ndrange`` loop, and the clear wiped the populations the scatter had
    already pushed into the neighbour's G_comp.
    """
    methods = _methods()
    host = methods[_HOST_ENTRY][0]
    assert "ti.kernel" not in methods[_HOST_ENTRY][1], (
        f"{_HOST_ENTRY} must NOT be a @ti.kernel -- a kernel cannot launch a "
        f"kernel, so the two-launch sequence is only expressible on the host"
    )
    callees = [
        n.func.attr for n in ast.walk(host)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    ]
    assert callees == ["reset_scalar_G", "step_ab_scalar_sources"], (
        f"{_HOST_ENTRY} must launch reset_scalar_G THEN "
        f"step_ab_scalar_sources (got {callees}); any other order re-creates "
        f"the clear-vs-scatter race"
    )
    expect_reset = {"step_ab_scalar_sources": False, "reset_scalar_G": True}
    expect_process = {"step_ab_scalar_sources": False, "reset_scalar_G": True}
    for name in _KERNEL_ENTRIES:
        fn = methods[name][0]
        calls = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == _BODY]
        assert len(calls) == 1, f"{name} should call {_BODY} exactly once"
        kw = {k.arg: k.value for k in calls[0].keywords}
        assert "reset" in kw, (
            f"{name} must pass reset= explicitly -- relying on the default is "
            f"how the race came back last time"
        )
        assert kw["reset"].value is expect_reset[name], (
            f"{name} passes reset={kw['reset'].value}, expected "
            f"{expect_reset[name]}"
        )
        assert kw["do_process"].value is expect_process[name], (
            f"{name} passes do_process={kw['do_process'].value}, expected "
            f"{expect_process[name]}"
        )


def test_no_call_site_pairs_reset_with_scatter():
    """Every call site of the body -- whatever its name -- must not ask for
    the clear and the scatter in the same launch.

    ``test_clear_and_scatter_are_never_in_the_same_launch`` pins the two
    KNOWN entries by name.  This gate drops the names and scans the whole
    module, so a THIRD entry added later (or a stray call anywhere) that
    passes ``reset=True`` together with ``do_process=False`` fails here
    instead of silently re-arming the race.  That combination IS the race:
    the clear then runs inside the same ``ti.ndrange`` loop as the scatter
    and eats the populations the scatter has already pushed into the
    neighbour's G_comp.

    Mutation-proven: adding a ``_fused_scalar_body(process=True,
    do_process=False, reset=True)`` call anywhere in the module turns it red.
    """
    offenders = []
    for node in ast.walk(_TREE):
        if not (isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)):
            continue
        if node.func.attr != _BODY:
            continue
        kw = {k.arg: k.value for k in node.keywords}
        reset, do_process = kw.get("reset"), kw.get("do_process")
        if reset is None or do_process is None:
            continue  # the named-entry gate already demands both explicitly
        if reset.value is True and do_process.value is False:
            offenders.append(ast.unparse(node))
    assert not offenders, (
        f"{_BODY} is called with reset=True AND do_process=False at "
        f"{sorted(set(offenders))} -- that pairing puts the G_comp clear in "
        f"the same parallel loop as the streaming scatter, which races it: "
        f"1/6 of Sum(H) destroyed per step (2/3 retained at an interior "
        f"fluid cell, 5/6 on the axis row) and every ax temperature field "
        f"decays to the Trange floor.  Never pass both."
    )


def test_gcomp_constant_clears_live_inside_the_reset_gate():
    """THE RACE GATE, localised to this tree's template route.

    ``_fused_scalar_body`` streams by SCATTER: the population a cell emits at
    (i, j) lands in a NEIGHBOUR's ``*_G_comp``.  A CONSTANT clear
    (``= 0.0``) executed in the same parallel loop therefore wipes
    populations the scatter has already pushed -- measured 1/6 of Sum(H) per
    step on the leg-2 operating point, and a Dirichlet wall front that froze
    after ~20 steps.

    This tree keeps the clear in the same body but gates it on the
    compile-time ``reset`` template, so a processing launch (``reset=False``)
    compiles it away entirely.  The clear is therefore legal ONLY inside
    ``if ti.static(reset):``.  This gate walks the body and fails on any
    constant G_comp write that is NOT under that gate.

    It complements the call-site gate above: that one pins WHAT the entries
    ask for, this one pins WHERE the clear may live.  Both are needed -- the
    gitee branch's fix (an out-of-loop ``_zero_scalar_G`` kernel) satisfies
    the second trivially but not the first; this tree satisfies the first but
    would fail the second the moment the clear slipped out of its gate.

    Mutation-proven: de-indenting the clear out of ``if ti.static(reset):``
    turns it red on the spot.
    """
    body_fn = _methods()[_BODY][0]
    parents = _parent_map(body_fn)
    offenders = []
    for node in ast.walk(body_fn):
        if not isinstance(node, ast.Assign):
            continue
        for t in node.targets:
            if "G_comp" not in ast.unparse(t):
                continue
            # A CONSTANT clear is the race.  `+=` IS the scatter, and a plain
            # `= H_val` is the legitimate move-then-book write.
            if not isinstance(node.value, ast.Constant):
                continue
            if not _inside_gate(node, parents, "ti.static(reset)"):
                offenders.append(
                    ast.unparse(t) + " = " + ast.unparse(node.value)
                )
    assert not offenders, (
        f"{_BODY} constants-clears *G_comp OUTSIDE the `if ti.static(reset)` "
        f"gate: {sorted(set(offenders))}.  The clear must be compile-time "
        f"gated on `reset`, so a processing launch (reset=False) cannot emit "
        f"it at all -- an ungated clear shares the parallel loop with the "
        f"streaming scatter and races it (1/6 of Sum(H) lost per step)."
    )


def test_ts_arm_stays_inside_the_temperature_gate():
    """Every ``TS_*`` reference in the body must sit inside
    ``if ti.static(self.LBM.temperature):``.

    gitee ``2545d690`` found the Phase-5 fusion (``2c82c691``) had dropped
    the TS arm OUT of that gate: the arm was then compiled for
    ``isThermal=False`` solvers that still run ``step_ab_scalar_sources``
    (pure-species / chemistry legs), and those have no ``TS_g_comp`` field
    (``_core.py`` allocates it only when temperature is on) --
    ``TaichiCompilationError: 'LBM2DAxialSolver' object has no attribute
    'TS_g_comp'`` at the first launch.  The gate lost its arm when the fusion
    added its ``if not do_process:`` wrapper.

    This tree already carries the re-gate (the arm is back at TS-arm indent
    under the temperature gate); this gate keeps it there.  It is purely
    syntactic, so it fires in milliseconds -- unlike the behavioural legs
    (``isThermal=False, isChemical=True`` solvers, e.g.
    ``test_ax_scalar_outflow_bc.py``), which only see it at compile time.

    Mutation-proven: de-indenting the TS arm out of the gate turns it red.
    """
    body_fn = _methods()[_BODY][0]
    parents = _parent_map(body_fn)
    gate = "ti.static(self.LBM.temperature)"
    offenders = []
    for node in ast.walk(body_fn):
        if not (isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Attribute)):
            continue
        text = ast.unparse(node)
        if ".TS_" not in text:
            continue
        # Walk up to the enclosing STATEMENT, then ask whether that
        # statement is behind the temperature gate.
        stmt = node
        while stmt is not None and not isinstance(stmt, ast.stmt):
            stmt = parents.get(stmt)
        if not _inside_gate(stmt, parents, gate):
            offenders.append(f"L{getattr(stmt, 'lineno', '?')}: {text}")
    assert not offenders, (
        f"{_BODY} touches TS_* outside `if {gate}:` at "
        f"{sorted(set(offenders))} -- an isThermal=False solver (pure species "
        f"/ chemistry leg) has no TS_g_comp field, so compiling that arm "
        f"raises TaichiCompilationError: 'LBM2DAxialSolver' object has no "
        f"attribute 'TS_g_comp' (gitee 2545d690)."
    )


def test_entries_only_delegate_to_the_shared_body():
    """Each kernel entry is an alias: exactly one statement, the body call."""
    methods = _methods()
    for name in _KERNEL_ENTRIES:
        fn = methods[name][0]
        calls = [
            n for n in ast.walk(fn)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
            and n.func.attr == _BODY
        ]
        assert len(calls) == 1, (
            f"{name} should delegate to {_BODY} exactly once, "
            f"found {len(calls)} calls"
        )


def _entries_defined_once():
    """name -> [FunctionDef, ...] counting every definition in the file."""
    out = {name: [] for name in _ENTRIES}
    for cls in [n for n in ast.walk(_TREE) if isinstance(n, ast.ClassDef)]:
        for fn in cls.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in out:
                out[fn.name].append(fn)
    return out


def test_public_entries_are_defined_exactly_once():
    """No shadowing: Python keeps the last same-named def, so a stale
    duplicate silently replaces the live implementation.  The perf refactor
    left exactly that -- a pair of legacy wrappers at the bottom of the class
    that shadowed the fused pair, one of them passing a keyword the target
    does not accept.  Deleted in the same hotfix; this gate keeps it out."""
    dupes = _entries_defined_once()
    for name, defs in dupes.items():
        assert len(defs) == 1, (
            f"{name} is defined {len(defs)} times in "
            f"LBM_ax/_step_sources.py (lines "
            f"{[d.lineno for d in defs]}); only the last one takes effect -- "
            f"delete the stale duplicate(s)"
        )


# Taichi type constructors / math helpers reached through self (class-level
# aliases such as `Vector = staticmethod(ti.Vector)`): legal inside a
# @ti.func, not methods to check.
_TI_CONSTRUCTORS = frozenset({"Vector", "Matrix"})


def _is_ti_alias(name):
    """True for names that resolve to a taichi module attribute (ti.max,
    ti.min, ti.abs, ...) -- class-level aliases, not class methods."""
    return name in _TI_CONSTRUCTORS or hasattr(ti, name)


_DELAY_IFS = {
    "TF": "t_phys >= self.LBM.TF_delay[None]",
    "TS": "t_phys >= self.LBM.TS_delay[None]",
    "chemistry": "t_phys >= self.LBM.chemistry_field_delay[None]",
}


def test_each_delay_gate_keeps_its_own_h_local_lifecycle():
    """The H_local escape, re-derived: in the pre-refactor code every scalar
    section (TF / TS / species) sat INSIDE its activation-delay ``if`` -- read
    H_local, sum it, collide, stream, all in one branch.  The perf refactor
    moved the TF section's body OUT of the ``t_phys >= TF_delay`` gate while
    leaving the ``H_local`` read inside it, so before the delay fired the body
    used an undefined name (TaichiNameError at compile time).  This gate pins
    the invariant: every delay gate that reads a distribution also contains
    the ``_ab_scalar_sum_H`` consumer inside the same gate."""
    methods = _methods()
    body_fn = methods[_BODY][0]
    gates = {}
    for node in ast.walk(body_fn):
        if isinstance(node, ast.If):
            for tag, test in _DELAY_IFS.items():
                if ast.unparse(node.test).strip() == test:
                    gates[tag] = node
    assert set(gates) == set(_DELAY_IFS), (
        f"expected delay gates {sorted(_DELAY_IFS)}, found {sorted(gates)}"
    )
    for tag, node in gates.items():
        inside = ast.unparse(node)
        assert "_ab_scalar_read(" in inside, (
            f"the {tag} delay gate no longer reads a distribution -- did the "
            f"activation logic change shape?"
        )
        assert "_ab_scalar_sum_H(" in inside, (
            f"the {tag} delay gate reads H_local but no longer consumes it "
            f"inside the gate -- the consumer moved out, which is the exact "
            f"2026-10-16 H_local-escape crash (TaichiNameError before the "
            f"delay fires)"
        )


def test_loop_locals_are_defined_at_the_loop_top():
    """r / u / rho / t_phys must be assigned directly in the ndrange body.

    The perf refactor moved these four loop locals INSIDE the
    ``if not do_process:`` guard while the chemistry section -- which
    consumes ``t_phys`` -- stayed OUTSIDE it at loop level.  Taichi
    block-scopes conditionally-assigned names, so the compile died with
    ``TaichiNameError: Name "t_phys" is not defined`` the moment the
    chemistry gate was reached.  The pre-refactor code had them
    unconditional; this gate keeps them so."""
    methods = _methods()
    body_fn = methods[_BODY][0]
    stmts = [s for s in body_fn.body
             if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    loop = stmts[0]
    assert isinstance(loop, ast.For), (
        f"expected the ndrange loop to be the first statement of {_BODY}"
    )
    top = {ast.unparse(s.targets[0]) for s in loop.body if isinstance(s, ast.Assign)}
    for name in ("r", "u", "rho", "t_phys"):
        assert name in top, (
            f"{name} must be assigned directly in the ndrange body (loop "
            f"level), not only inside a conditional branch -- sections "
            f"outside the do_process guard consume it"
        )


def test_reset_only_entry_skips_the_processing_guard():
    """reset_scalar_G is a zero-only entry; the processing entry runs the
    body.  The perf refactor passed ``do_process=False`` from all of them,
    which made ``if not do_process:`` dead code and silently turned the
    reset-only entry into a full processing pass (the pre-refactor
    ``reset_scalar_G`` only zeroed G_comp)."""
    methods = _methods()
    expect = {
        "step_ab_scalar_sources": False,
        "reset_scalar_G": True,
    }
    for name, want in expect.items():
        fn = methods[name][0]
        calls = [n for n in ast.walk(fn)
                 if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == _BODY]
        assert len(calls) == 1, f"{name} should call {_BODY} exactly once"
        kw = {k.arg: k.value for k in calls[0].keywords}
        assert "do_process" in kw, f"{name} must pass do_process explicitly"
        got = kw["do_process"].value
        assert got is want, (
            f"{name} passes do_process={got}, expected {want} -- "
            f"reset-only means True (skip processing), the two processing "
            f"entries mean False"
        )


def test_body_calls_only_func_helpers():
    """The legality proof of the demotion, re-derived on every run: every
    method the body invokes must itself be a @ti.func.  A future edit that
    routes a kernel through the body fails here instead of resurrecting the
    nested-kernel compile error in 10 ax modules."""
    methods = _methods()
    body_fn = methods[_BODY][0]
    callees = sorted({
        n.func.attr for n in ast.walk(body_fn)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
    })
    assert callees, f"{_BODY} calls no helpers -- did the fusion change?"
    for name in callees:
        if _is_ti_alias(name):
            continue
        assert name in methods, (
            f"{_BODY} calls self.{name}, which is not a method of "
            f"LBM_ax/_step_sources.py -- verify it is a @ti.func elsewhere"
        )
        decs = methods[name][1]
        assert "ti.func" in decs, (
            f"{_BODY} calls self.{name} with decorators {decs}; a @ti.func "
            f"body may only call @ti.func helpers -- calling a kernel from "
            f"it is the exact 2026-10-16 crash"
        )
        assert "ti.kernel" not in decs, (
            f"{_BODY} calls self.{name}, a @ti.kernel -- nested-kernel crash"
        )

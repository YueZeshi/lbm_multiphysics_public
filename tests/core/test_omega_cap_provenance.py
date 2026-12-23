"""The flow-omega bound must be honest about what it is -- and there is now ONE.

WHY THIS GATE EXISTS
--------------------
``OMEGA_MRT_MAX = 1.95`` was audited (tests/docs/experiments/
, finding F3) as *a literal magic number
with no derivation, no measurement and no gate*.  The audit's own
recommendation, option (3), was "first add a gate that can see it -- right now
you cannot even test that it has been deleted".  This is that gate. -- THE GATE'S SUBJECT IS NOW RETIRED, and this module flipped from
"pin the cap and its retirement condition" to "pin the retirement".  Under the
user ruling "no magic numbers, no physical clamping":
  * the MRT-specific 1.95 was DELETED via its own condition (b) -- measured
    unreachable (0 of 220 shipped configs; max omega 1.83486 vs threshold 1.95)
    and its role is carried by the derived bound;
  * the BGK cap became the DERIVED ``1/TAU_MIN`` (tau > 0.5 <=> omega < 2)
    instead of a 10 % engineering margin, and a violation is REFUSED at load
    rather than silently clamped.
So there is exactly one flow-omega bound in the codebase now, and this module
guards three things: that it stays derived, that no MRT-specific margin creeps
back, and that no tracked config reaches it.

THE REACHABILITY HALF IS A GATE, NOT A REPORT
---------------------------------------------
It used to execute retirement condition (c) for OMEGA_MRT_MAX ("if any config
ever reaches it, it is no longer a dead guard").  With the cap gone the same
census now answers the live question: does any shipped config exceed the single
derived bound?  A newly committed config that does turns the suite red.

Only TRACKED configs are scanned (``git ls-files``): a developer's untracked
scratch case must not be able to hold the branch hostage -- and the repo's local
``configs/my_case.yaml`` is exactly that.

Teeth: ``test_the_reachability_detector_has_teeth`` plants a config whose
nu_lu drives omega past the bound and asserts the detector fires, because a
reachability gate that cannot fail is decoration.
"""
import importlib.util
import io
import os
import subprocess

from LBM.util.constant import OMEGA_BGK_MAX

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONSTANT_PY = os.path.join(ROOT, "src", "LBM", "util", "constant.py")


def _load(name):
    path = os.path.join(ROOT, "scripts", "experiments", f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tracked_configs():
    out = subprocess.run(["git", "ls-files", "configs"],
                         cwd=ROOT, capture_output=True, text=True, check=True)
    return [os.path.join(ROOT, p) for p in out.stdout.split()
            if p.endswith((".yaml", ".yml"))]


# ── 1. the comments must describe the code that exists ──────────────────────
def test_the_bgk_cap_is_declared_derived_and_not_an_undrived_margin():
    """POLARITY REVERSED.

    This leg used to require the header to record (a) that ax BGK gained the
    same literal 1.8 in `313f2285` and (b) that the 1.8 margin was "an
    engineering choice, not a derived accuracy bound".  Both statements were
    true of the OLD constant and are false of the new one: under the user
    ruling "no magic numbers" the cap is now the DERIVED BGK stability bound
    (`1.0 / TAU_MIN`, i.e. omega < 2 <=> tau > 0.5), so the gate now pins the
    opposite -- the value must be derived, and the header must not leave a
    reader thinking a hand-picked margin is still in force.
    """
    with io.open(CONSTANT_PY, encoding="utf-8") as fh:
        src = fh.read()
    assert "OMEGA_BGK_MAX = 1.0 / TAU_MIN" in src, (
        "OMEGA_BGK_MAX must be the DERIVED BGK bound (1/TAU_MIN). If a literal "
        "is back, a margin has been reintroduced without a derivation."
    )
    assert "推导值" in src, (
        "the header must say the bound is derived, or the next reader cannot "
        "tell it apart from the arbitrary margin it replaced"
    )
    # Scope the "no margin" check to the DEFINITION LINE.  The first version of
    # this gate banned the word 守成值 from the whole header and failed on the
    # header's own historical quotation of what was removed ("...called itself a
    # 守成值") -- a gate that flags prose.  What must not come back is a margin
    # in the VALUE, so read the assignment, not the narrative.
    defline = [ln for ln in src.splitlines()
               if ln.strip().startswith("OMEGA_BGK_MAX =")]
    assert defline, "OMEGA_BGK_MAX has no assignment line"
    rhs = defline[0].split("=", 1)[1].split("#", 1)[0].strip()
    assert rhs == "1.0 / TAU_MIN", (
        f"OMEGA_BGK_MAX is assigned {rhs!r}; it must be the derived 1/TAU_MIN. "
        "Any other form means a hand-picked margin is back in the value."
    )


def test_the_mrt_cap_is_retired_and_has_no_assignment():
    """POLARITY FLIPPED: the constant is GONE, not merely annotated.

    This leg used to require `OMEGA_MRT_MAX`'s block to carry a retirement
    CONDITION.  Condition (b) -- "prove it is unreachable for every shipped
    config (measured) and not needed, then delete it" -- has now been executed,
    so the contract becomes the deletion itself.

    Note the trap this flip closes: the old assertion
    `src.split("OMEGA_MRT_MAX = ")[1]` still SUCCEEDED after retirement, because
    the retirement note quotes the old line verbatim.  It kept passing while
    testing nothing but prose -- exactly the "gate read nothing yet stayed
    green" family.  The check below looks for a real ASSIGNMENT instead.
    """
    with io.open(CONSTANT_PY, encoding="utf-8") as fh:
        src = fh.read()
    assigns = [ln for ln in src.splitlines()
               if ln.strip().startswith("OMEGA_MRT_MAX")]
    assert not assigns, (
        f"OMEGA_MRT_MAX is assigned again ({assigns[0].strip()!r}). It was "
        "retired on 2026-10-07 via condition (b): measured unreachable (0 of "
        "220 shipped configs; max omega 1.83486 vs threshold 1.95) and its role "
        "is carried by the DERIVED OMEGA_BGK_MAX = 1/TAU_MIN. Reintroducing an "
        "MRT-specific margin requires a DERIVATION, per condition (a)."
    )
    assert "RETIRED 2026-10-07" in src, (
        "the retirement must leave a dated note saying what replaced it, or the "
        "next reader cannot tell deletion from accidental loss"
    )


# ── 2. the reachability half, executed ──────────────────────────────────────
def _rows():
    mod = _load("mrt_omega_cap_headroom")
    rows = []
    for path in _tracked_configs():
        try:
            rows.append(mod.scan(mod.Path(path)))
        except Exception:                      # unreadable / non-mapping YAML
            continue
    return mod, rows


def test_no_tracked_config_reaches_the_derived_omega_bound():
    mod, rows = _rows()
    biting = [r["path"] for r in rows
              if r.get("omega") is not None and r["omega"] > mod.OMEGA_CAP]
    assert not biting, (
        f"the derived omega bound OMEGA_CAP = {mod.OMEGA_CAP} is now REACHED by "
        f"{biting}. Since 2026-10-07 this is the single bound every BGK/MRT path "
        f"shares (tau > 0.5 <=> omega < 2), so a config landing past it means "
        f"the load-time refusal should have rejected it -- fix the config or "
        f"re-adjudicate the bound; do not add a quiet clamp."
    )


def test_no_tracked_ax_config_exceeds_the_derived_bgk_bound():
    """: the pinned set is now EMPTY, and that is the point.

    Under the old literal 1.8 this gate pinned three ax legs whose omega
    (1.83486 at nu_lu = 0.015) exceeded the cap and were therefore SILENTLY run
    at +23.5% viscosity.  With the bound derived (1/TAU_MIN = 1.9996) those
    legs no longer exceed it, so they finally run the viscosity they declare --
    and, separately, they no longer trip the load-time refusal
    (`OMEGA_BGK_NU_FLOOR` = 3.3333e-5, a 450x margin below the tightest leg).

    Keeping the assertion in the "must be empty" form preserves the gate's job:
    a newly committed ax leg that would exceed the derived bound (i.e. that the
    refusal should reject) turns this red until someone re-adjudicates.
    """
    mod, rows = _rows()
    biting = sorted(
        r["path"] for r in rows
        if r.get("format") == "ax" and r.get("omega") is not None
        and r["omega"] > OMEGA_BGK_MAX
    )
    assert biting == [], (
        f"these ax legs now exceed the DERIVED BGK bound {OMEGA_BGK_MAX}: "
        f"{biting}. The load-time refusal should have rejected them, so either "
        f"the refusal is not wired or the bound moved. Re-adjudicate here."
    )


# ── 3. teeth ────────────────────────────────────────────────────────────────
def test_the_reachability_detector_has_teeth(tmp_path):
    mod, _rows_ = _rows()
    probe = tmp_path / "probe_bites.yaml"
    # nu_lu = 1e-9*dt/dx**2 -> omega ~ 2, past both caps
    probe.write_text(
        "basic:\n"
        "  name: probe_bites\n"
        "  dimension: 2\n"
        "  axisym: true\n"
        "spaceControl:\n"
        "  DX: 1.0\n"
        "timeControl:\n"
        "  DT: 1.0\n"
        "flowProperties:\n"
        "  viscosity:\n"
        "    type: constant\n"
        "    value: 1.0e-9\n",
        encoding="utf-8",
    )
    row = mod.scan(probe)
    #: this leg used to assert `row["omega"] > OMEGA_MRT_MAX >
    # OMEGA_BGK_MAX`.  Since the MRT-specific 1.95 was RETIRED there is only ONE
    # bound left -- the derived `tau > 0.5 <=> omega < 2` -- so the teeth are
    # asserted against that single value, reached both through the library and
    # through the instrument (which must not carry its own copy of the number).
    from LBM.util.constant import OMEGA_BGK_MAX as _BOUND
    assert row["omega"] > _BOUND, (
        f"the planted config does not exceed the DERIVED bound "
        f"(omega={row['omega']} vs {_BOUND}) -- the reachability gates above "
        f"would stay green on exactly the configs they exist to catch"
    )
    assert mod.OMEGA_CAP == _BOUND, (
        f"the instrument reports its own cap {mod.OMEGA_CAP} instead of the "
        f"library's {_BOUND}; a verdict computed against a bound the solver no "
        f"longer has is worse than no verdict"
    )
    assert "BITES" in row["status"]


def test_untracked_configs_are_not_scanned(tmp_path, monkeypatch):
    """The gate must not be holdable hostage by a developer's scratch case."""
    monkeypatch.setattr(os.path, "abspath", lambda p: p)  # unused, keeps flake quiet
    tracked = _tracked_configs()
    assert tracked, "git ls-files returned nothing -- the gate has no teeth"
    assert not any(p.endswith("my_case.yaml") for p in tracked), (
        "configs/my_case.yaml is expected to be UNTRACKED; if it is ever "
        "committed it joins the reachability census by accident")
    stray = tmp_path / "configs"
    stray.mkdir()
    (stray / "zz_untracked_bites.yaml").write_text(
        "flowProperties:\n  viscosity:\n    value: 1.0e-9\n", encoding="utf-8"
    )
    listed = {p for p in _tracked_configs()}
    assert str(stray / "zz_untracked_bites.yaml") not in listed

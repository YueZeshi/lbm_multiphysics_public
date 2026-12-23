"""Standing gate on `scripts/experiments/ax_dead_field_census.py`.

The census answers one question about the axial solver: does anything actually
read the state a config key writes?  Two findings from are what this
gate keeps from coming back:

* `inert_idx` / `_inert_nonfix_idx` -- written by `set_inert_specie`, and a
  comment there asserted the second one was "used by the macro kernel to
  recompute the inert fraction".  Nothing read either field; the inert fraction
  is carried by `sp_isInert`, which IS read.  A prose claim about a wiring that
  does not exist is how a config key ends up declared by 158 files and consulted
  by none.
* `wall_pair_delta` / `spec_z` / the lattice-radius field `lr` -- allocated or
  assigned, zero readers repo-wide.

Those three are spelled as bare names on purpose: `merge_orphan_call_scan` counts
an attribute-spelling mention (the form "receiver dot field-name") as a call site
even inside prose, so writing the retired field that way here makes the standing
merge gate report an orphan -- twice, the second time in the very sentence
explaining it (measured: `lr` flagged at the register line, then again
at this note). Scope of that blindness is exactly docstrings: the two comments in
`LBM_ax/_core.py` that carry the same dotted spelling are not counted, and neither
are short string literals (those come back as "informational"). The scanner's
over-inclusion is deliberate, so the compliant move is to name retired fields bare
here and leave the dotted spelling to the census output.

Legs, in the order they fail:

1. the census can see the corpus at all (denominator -- a scan that reads
   nothing must not be allowed to report green; the repo's own first
   role-header gate died this way);
2. no field is `DEAD-DECLARED`: a config key that reaches a setter whose writes
   nobody reads;
3. the three deleted fields stay deleted (their names must not reappear as
   writes anywhere in LBM_ax);
4. the census's eyes: blank the reader corpus and every verdict must collapse
   (bidirectional tamper test, same discipline as `test_extract_kernel_formulas`).

All legs are pure Python/AST: no Taichi, no solver, no field allocation, so this
runs in the default lane (`-m 'not slow'`).
"""
from __future__ import annotations

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "ax_dead_field_census.py"


@pytest.fixture(scope="module")
def census_mod():
    spec = importlib.util.spec_from_file_location("ax_dead_field_census", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def corpus(census_mod):
    lines = census_mod._corpus()
    assert lines, "NO TEETH: the census read no source lines at all"
    return lines


@pytest.fixture(scope="module")
def rows(census_mod, corpus):
    out = census_mod.census(corpus, declared=census_mod._declared_counts())
    assert out, "NO TEETH: the census read no ax fields at all"
    return out


class TestCensusCanSee:
    def test_denominator_is_large_enough_to_mean_something(self, rows):
        assert len(rows) >= 100, (
            f"only {len(rows)} fields scanned -- the write-set walk broke, and a "
            "green 'no dead fields' from an empty scan is a lie")
        assert any(r["verdict"] == "LIVE" for r in rows), "nothing is LIVE: blind scan"

    def test_readers_come_from_outside_the_ax_package_too(self, rows):
        """The corpus must span src/LBM, not just LBM_ax/.

        Scoping reads to LBM_ax/ called `nx`/`ny` dead, because the shared mixins
        in common/ are what consume them -- a false positive that would have
        licensed deleting live state.
        """
        outside = [r for r in rows
                   if any(not h.startswith("src/LBM/LBM_ax/") for h in r["readers"])]
        assert outside, "no field is read outside LBM_ax/ -- the read corpus is too narrow"


class TestNoDeclaredDeadFields:
    def test_no_config_key_dispatches_to_unread_state(self, rows):
        dead = [r for r in rows if r["verdict"] == "DEAD-DECLARED"]
        assert not dead, [
            f"{r['field']} is written by {r['loader_keys']} and read by nothing; "
            f"writers={r['writes']}" for r in dead]


class TestRetiredFieldsStayRetired:
    @pytest.mark.parametrize("field", [
        "inert_idx", "_inert_nonfix_idx", "wall_pair_delta", "spec_z", "lr"])
    def test_field_is_not_written_again(self, rows, field):
        found = next((r for r in rows if r["field"] == field), None)
        assert found is None, (
            f"{field} is assigned again in LBM_ax. It was removed 2026-10-06 with "
            "zero readers repo-wide; if a read site was added on purpose, extend "
            "this leg to require it rather than deleting the leg.")

    def test_the_inert_wiring_that_remains_is_the_live_one(self, rows):
        """`sp_isInert` is the field the deleted ones claimed to back."""
        by_name = {r["field"]: r for r in rows}
        assert "sp_isInert" in by_name, "inert bookkeeping field vanished entirely"
        assert by_name["sp_isInert"]["verdict"] == "LIVE"


class TestCensusHasTeeth:
    def test_whitelist_entries_carry_a_reason(self, census_mod):
        """The exemption list cannot become a quiet dumping ground."""
        for field, why in census_mod.WHITELIST.items():
            assert isinstance(why, str) and len(why) >= 40, (
                f"{field}: an exemption needs a stated reason long enough to be "
                "checkable, not a label")

    def test_a_whitelisted_field_that_gained_readers_must_leave_the_list(
            self, census_mod, rows):
        """Bidirectional: a stale exemption hides a live field as well."""
        by_name = {r["field"]: r for r in rows}
        for field in census_mod.WHITELIST:
            row = by_name.get(field)
            if row is None:
                continue          # retired outright -- TestRetiredFields handles it
            assert not row["readers"], (
                f"{field} is now read at {row['readers'][:2]} -- drop it from "
                "WHITELIST so the census tracks it normally")

    def test_empty_reader_corpus_collapses_every_verdict(self, census_mod):
        """Except the registered exemptions -- and those are policed separately.

        A blanket "0 LIVE" claim would fail for the two WHITELIST fields by
        construction, and the tempting fix would be to delete this leg.  Instead
        the exemption set is subtracted here, and kept honest by
        test_a_whitelisted_field_that_gained_readers_must_leave_the_list, so the
        list cannot absorb the teeth test.
        """
        rows = census_mod.census([], declared={})
        assert rows, "the write set vanished -- the scan is broken, not clean"
        strays = [r["field"] for r in rows
                  if r["verdict"] == "LIVE" and r["field"] not in census_mod.WHITELIST]
        assert not strays, (
            f"{len(strays)} field(s) stayed LIVE with no reader corpus: the "
            "verdict does not depend on the scan, so the census cannot warn")
        # and the exemptions must be a small, deliberate fraction of the corpus
        assert len(census_mod.WHITELIST) <= max(2, len(rows) // 50), (
            f"{len(census_mod.WHITELIST)} exemptions over {len(rows)} fields -- the "
            "list is now the rule, not the exception")

    def test_deleting_one_reader_moves_one_verdict(self, census_mod):
        base = {r["field"]: r for r in census_mod.census(census_mod._corpus(),
                                                        declared={})}
        single = next((r for r in base.values()
                       if r["verdict"] == "LIVE" and len(r["readers"]) == 1), None)
        if single is None:
            pytest.skip("no single-reader field in the current tree")
        rel, lineno = single["readers"][0].rsplit(":", 1)
        tampered = [(r, i, s) for (r, i, s) in census_mod._corpus()
                    if not (r == rel and i == int(lineno))]
        after = {r["field"]: r for r in census_mod.census(tampered, declared={})}
        assert after[single["field"]]["verdict"] != "LIVE", (
            f"removing the only reader of {single['field']} still reported LIVE")


def test_the_census_and_the_gates_read_the_same_shipped_corpus(census_mod):
    """Two instruments claiming "every shipped config" must read one file list.

    The census keeps its own ``tracked_configs()`` (a script may not import from
    ``tests/``), so the agreement itself is what gets pinned here -- the same
    pattern ``test_ax_bgk_omega_clamp`` uses for its two reachability scanners.
    A fork in this definition is what made three corpus gates machine-dependent on: the working-tree glob counted the gitignored scratch
    ``configs/my_case.yaml`` as shipped, and non-recursive forms missed
    ``configs/studies/**``.
    """
    from config_corpus import shipped_relpaths

    theirs = {p.relative_to(ROOT).as_posix() for p in census_mod.tracked_configs()}
    mine = shipped_relpaths(root=ROOT)
    assert theirs == mine, (
        f"corpus forked -- only census: {sorted(theirs - mine)[:5]} / "
        f"only gates: {sorted(mine - theirs)[:5]}")
    assert len(theirs) >= 200, f"only {len(theirs)} configs read: denominator collapsed"

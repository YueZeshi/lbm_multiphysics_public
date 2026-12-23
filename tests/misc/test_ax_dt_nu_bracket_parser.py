"""Zero-JIT gate for the nu_lu bracket instrument's own judgement logic.

Why this file exists ( measured): the published table of this bracket was
first transcribed BY EYE from four logs, and three of its four rows were wrong --
nu_lu 0.030/0.050/0.075 were written as GROWTH at steps 1363/226/420 while the logs say
``CLEAN through 1500 steps``.  The misread flipped the section's conclusion ("nu_lu is
not the control variable") and destroyed the grid window TDW acceptance needs.  The
instrument (``scripts/experiments/ax_dt_nu_bracket.py``) now does the transcribing, and
this gate checks that its four verdict paths actually fire.

The first run of the instrument also produced a label that said the OPPOSITE of its
data: a budget with no failed arm printed "all FAILED".  That is leg
``test_all_clean_budget_is_labelled_all_clean`` -- the same sin the instrument exists to
prevent, committed inside the instrument itself.

Default lane, no Taichi, no field allocation.
"""
from __future__ import annotations

from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import ax_dt_nu_bracket as nbr  # noqa: E402


def _arm(nu_lu, steps, verdict, fail_step=None, omega=None):
    return {"nu_lu": nu_lu, "steps": steps, "tag": f"nu{nu_lu}_s{steps}",
            "rc": 0, "nu_lu_read": nu_lu, "omega": omega, "verdict": verdict,
            "fail_step": fail_step, "fail_t": None}


class TestTheBracketLogic:
    def test_monotone_bracket_names_the_measured_floor(self):
        arms = [_arm(0.015, 1500, "FAILED", 407),
                _arm(0.01875, 1500, "FAILED", 463),
                _arm(0.0225, 1500, "CLEAN"),
                _arm(0.03, 1500, "CLEAN")]
        text, rc = nbr.bracket(arms)
        assert rc == 0, text
        assert "nu_min in (0.01875, 0.0225]" in text, text
        # the grid window this section was rewritten for
        assert "0.675 mm" in text, text

    def test_non_monotone_refuses_to_yield_a_threshold(self):
        # a clean arm BELOW the highest failure: nu_lu cannot be the sole control
        arms = [_arm(0.015, 1500, "FAILED", 407),
                _arm(0.01875, 1500, "CLEAN"),
                _arm(0.0225, 1500, "FAILED", 900)]
        text, rc = nbr.bracket(arms)
        assert rc == 1, text
        assert "NON-MONOTONE" in text, text
        assert "nu_min" not in text, text

    def test_missing_arm_is_no_verdict_and_not_clean(self):
        arms = [_arm(0.015, 1500, "FAILED", 407),
                _arm(0.03, 1500, "NO-VERDICT")]
        text, rc = nbr.bracket(arms)
        assert rc == 1, text
        assert "NO-VERDICT" in text, text
        assert "NOT clean" in text, text

    def test_all_clean_budget_is_labelled_all_clean(self):
        """Teeth for the label bug the instrument shipped with.

        A budget whose arms are all CLEAN has no failed arm inside it, so it brackets
        nothing -- and it must be described as "all CLEAN", not as "all FAILED".  The
        first version printed the opposite because the side label was chosen from the
        list that was NOT empty.
        """
        arms = [_arm(0.0225, 6000, "CLEAN"), _arm(0.03, 6000, "CLEAN")]
        text, rc = nbr.bracket(arms)
        assert rc == 1, text
        assert "all CLEAN" in text, text
        assert "all FAILED" not in text, text

    def test_all_failed_budget_is_labelled_all_failed(self):
        arms = [_arm(0.015, 6000, "FAILED", 407), _arm(0.01875, 6000, "FAILED", 463)]
        text, rc = nbr.bracket(arms)
        assert rc == 1, text
        assert "all FAILED" in text, text

    def test_budgets_are_never_pooled(self):
        """A 1500-step failure and a 6000-step clean at the SAME nu_lu are not a
        non-monotonicity -- they are a window question.  Pooling the budgets would
        turn "the short window is not proof of stability" into "nu_lu is not the
        control variable", which is the exact false conclusion this batch is fixing.
        """
        arms = [_arm(0.015, 1500, "FAILED", 407),
                _arm(0.0225, 1500, "CLEAN"),
                _arm(0.0225, 6000, "FAILED", 5200)]
        text, rc = nbr.bracket(arms)
        assert "NON-MONOTONE" not in text, text
        assert "budget-dependent" in text, text
        assert rc == 1, text


class TestTheInstrumentReadsItsOwnInputs:
    def test_dx_max_formula_is_the_stated_one(self):
        """dx_max = 0.1 cs nu_phys / (u nu_min), checked by its SCALE LAWS.

        Asserting the closed form against the same closed form is tautological, so the
        legs are the invariances a wrong arrangement of the four symbols would break:
        halving nu_min doubles dx_max, doubling nu_phys doubles it, doubling u halves it,
        and doubling cs doubles it (the Ma bound is linear in cs).  Plus the published
        reading, which is what the section quotes.
        """
        base = nbr._dx_max(0.0225)
        assert base == pytest.approx(0.675, abs=5e-4)     # the number in the report
        assert nbr._dx_max(0.01125) == pytest.approx(2 * base, rel=1e-12)
        assert nbr._dx_max(0.045) == pytest.approx(base / 2, rel=1e-12)
        assert nbr._dx_max(0.0225, nu_phys=3e-5) == pytest.approx(2 * base, rel=1e-12)
        assert nbr._dx_max(0.0225, u=0.114) == pytest.approx(base / 2, rel=1e-12)
        assert nbr._dx_max(0.0225, cs=(2.0 ** 0.5) / (3.0 ** 0.5)) == pytest.approx(
            base * 2.0 ** 0.5, rel=1e-12)
        # the deprecated reading, kept so the 0.82 mm in the report stays attributable
        assert nbr._dx_max(0.0185185) == pytest.approx(0.8204, abs=5e-4)

    def test_parse_arms_defaults_and_pairs(self):
        assert nbr.parse_arms("0.0225:1500,0.03") == [(0.0225, 1500), (0.03, 1500)]

    def test_the_published_arm_list_is_a_bracket_at_every_budget(self):
        """The default plan must be able to produce a bracket, not just a table.

        If someone trims the list so that a budget holds only one verdict, the
        instrument prints NO BRACKET -- which is fine for a single run but must not
        become the shipped default silently.
        """
        for budget in {steps for _, steps in nbr.DEFAULT_ARMS}:
            group = [nu for nu, steps in nbr.DEFAULT_ARMS if steps == budget]
            assert len(group) >= 2, f"budget {budget} has {group}: cannot bracket"

    def test_the_leg_yaml_is_tracked_not_in_the_config_corpus(self):
        """The judgement leg lives outside ``configs/`` on purpose.

        It is the T*_dt1e3 leg that ``ab802568`` untracked for failing the inlet-comment
        honesty gate; re-tracking it under ``configs/`` would relight that gate.  So the
        contract is: tracked path, and NOT inside the in-service corpus.
        """
        from config_corpus import shipped_relpaths

        assert nbr.CASE.is_file(), (
            f"{nbr.CASE} missing -- a bracket against a config that does not exist "
            f"has no reading")
        rel = nbr.CASE.relative_to(_ROOT).as_posix()
        assert rel not in shipped_relpaths(), (
            f"{rel} is inside the in-service corpus; this leg must stay outside "
            f"configs/ (it fails the inlet-comment honesty gate by design)")

    def test_the_probe_actually_persists_each_log(self):
        """A verdict parsed from a pipe that was thrown away is not reproducible."""
        assert "LOG_DIR" in Path(nbr.__file__).read_text(encoding="utf-8")
        assert nbr.LOG_DIR.name == "nu_bracket", nbr.LOG_DIR


class TestTheRegexesMatchWhatTheProbePrints:
    """The parser is the transcription.  If the probe's wording moves, the parser must
    fail loudly -- never silently report NO-VERDICT for an arm that did report.
    """

    def test_failed_and_clean_lines_parse(self):
        sample_fail = ("[probe] tag=nu0.015_s1500 FAILED at step 407 "
                       "(t = 0.407 s)")
        sample_clean = ("[probe] tag=nu0.03_s1500 CLEAN through 1500 steps "
                        "(rho_max stayed under 1.0e+06)")
        fm = nbr.FAILED_RE.search(sample_fail)
        cm = nbr.CLEAN_RE.search(sample_clean)
        assert fm and fm.group(1) == "407", sample_fail
        assert cm and cm.group(1) == "1500", sample_clean

    def test_the_nu_line_parses_the_childs_own_arithmetic(self):
        line = ("[probe] nu_phys=2.25e-05 -> nu_lu=0.022500  "
                "omega=1/(3nu+0.5)=1.76211 cap=1.8  CLAMP BINDS = False")
        m = nbr.NURE_RE.search(line)
        assert m is not None, line
        assert float(m.group(1)) == pytest.approx(0.0225, rel=1e-9)
        assert float(m.group(2)) == pytest.approx(1.76211, rel=1e-5)

    def test_parser_is_not_satisfied_by_an_unrelated_number(self):
        """Anti-tautology: the patterns must require the probe's own wording."""
        assert nbr.FAILED_RE.search("rho_max = 407 at step 3") is None
        assert nbr.CLEAN_RE.search("0 steps") is None

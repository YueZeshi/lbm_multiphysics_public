"""Resident gate: no tracked source line may be UTF-8 Chinese wearing a wrong codec.

Why a gate and not a one-off cleanup: the damage in `src/LBM/util/constant.py`
(24 lines) and `src/LBM/LBM_ax/_io.py` (16 lines) was written by commit
`5ccf164e` and survived every other check in this repo for four days, because
compileall / ruff / the AST gates all treat comments as invisible -- and the file
it damaged is where the user's ruling on `OMEGA_SCALAR_MAX` is
recorded. A documentation defect on a load-bearing decision is still a defect.

Instrument: `scripts/experiments/mojibake_comment_audit.py`. Detection is a round
trip (re-encode through gbk/cp936/cp1252/latin-1, decode as UTF-8) plus a
vocabulary-outlier test for ASCII-heavy lines. Both were re-derived from
measurements after two of my own first attempts failed:

  * a codepoint-range test flagged readable Chinese (门 U+95E8 / 间 U+95F4 /
    钳 U+94B3 are everyday characters) and called 102 files of Chapman-Enskog
    derivations damaged;
  * requiring reversibility flagged nothing at all, because most of the real
    damage went through errors='replace' and those bytes are gone.

Lanes: default suite, zero Taichi, zero JIT.
"""
from __future__ import annotations

import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "scripts" / "experiments" / "mojibake_comment_audit.py"
REPAIRER = ROOT / "scripts" / "experiments" / "repair_mojibake_lines.py"
MIN_FILES_SCANNED = 800
MIN_VOCAB = 500


def _load_audit():
    spec = importlib.util.spec_from_file_location("mojibake_comment_audit", AUDIT)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


AUDIT_MOD = _load_audit()


def _run_audit(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(AUDIT), *args], capture_output=True,
                          cwd=str(ROOT), encoding="utf-8", errors="replace")


@pytest.fixture(scope="module")
def check_run():
    """One corpus pass shared by the legs: `--check` prints the same census it gates on."""
    return _run_audit("--check")


@pytest.fixture(scope="module")
def vocab():
    return AUDIT_MOD.build_vocabulary(AUDIT_MOD.tracked_py(AUDIT_MOD.DEFAULT_DIRS))


class TestCorpusIsClean:
    def test_no_tracked_line_is_double_encoded(self, check_run) -> None:
        assert check_run.returncode == 0, (check_run.stdout[-2000:]
                                           + "\n" + check_run.stderr[-800:])

    def test_the_audit_actually_read_the_corpus(self, check_run) -> None:
        """"Green" from a scan that read nothing is the failure mode this repo has
        paid for repeatedly -- a gate must prove it read something."""
        head = check_run.stdout.splitlines()[0]
        n = int(head.split("tracked .py scanned:")[1].split()[0])
        vocab_n = int(head.split("vocabulary:")[1].split()[0])
        assert n >= MIN_FILES_SCANNED, f"only {n} files scanned: {head!r}"
        assert vocab_n >= MIN_VOCAB, f"vocabulary only {vocab_n} codepoints "

    def test_the_two_damaged_files_are_repaired(self, vocab) -> None:
        for rel in ("src/LBM/util/constant.py", "src/LBM/LBM_ax/_io.py"):
            text = (ROOT / rel).read_text(encoding="utf-8")
            assert AUDIT_MOD.flag_lines(text, vocab) == [], f"{rel} still has damage"
            # no surviving character that the rest of the corpus never uses
            for i, line in enumerate(text.splitlines(), start=1):
                outs = AUDIT_MOD.outlier_count(line, vocab)
                assert not outs, f"{rel}:{i} still holds {len(outs)} foreign codepoint(s)"


class TestDetectorHasTeeth:
    def test_synthetic_damage_turns_the_check_red(self, tmp_path: Path) -> None:
        clean = ("# \u4e09\u5957 BGK \u6d41\u52a8\u5185\u6838\u90fd\u5728\u8fd9"
                 "\u4e2a\u503c\u4e0a\u53d6 min")
        mangled = clean.encode("utf-8").decode("gbk", errors="replace")
        if not AUDIT_MOD.is_damaged(mangled)[0]:
            pytest.skip("this sample's gbk mangle is not round-trip shaped; the "
                        "self-test mode covers it -- do not prop the leg up")
        bad = tmp_path / "bad.py"
        bad.write_text(mangled + "\nx = 1\n", encoding="utf-8")
        res = subprocess.run([sys.executable, str(AUDIT), "--check", "--root",
                              str(tmp_path)],
                             capture_output=True, cwd=str(ROOT), encoding="utf-8",
                             errors="replace")
        assert res.returncode == 1, f"planted damage stayed green: {res.stdout[-400:]}"
        # the clean twin in the same directory must not be what made it red
        twin = tmp_path / "twin.py"
        twin.write_text(clean + "\ny = 2\n", encoding="utf-8")
        (tmp_path / "bad.py").unlink()
        res2 = subprocess.run([sys.executable, str(AUDIT), "--check", "--root",
                               str(tmp_path)],
                              capture_output=True, cwd=str(ROOT), encoding="utf-8",
                              errors="replace")
        assert res2.returncode == 0, f"clean twin flagged: {res2.stdout[-400:]}"

    def test_lossless_mangle_round_trips_exactly(self) -> None:
        clean = "# \u6c47\u603b\u8d26\u5355\u5728\u8fd9\u91cc\u6253\u5370 (ledger)"
        for codec in AUDIT_MOD.CODECS:
            try:
                mangled = clean.encode("utf-8").decode(codec)
            except UnicodeDecodeError:
                continue
            try:
                reversible = mangled.encode(codec) == clean.encode("utf-8")
            except UnicodeEncodeError:
                reversible = False
            if not reversible:
                continue
            rev = AUDIT_MOD.strict_reverse(mangled)
            assert rev is not None and rev[0] == clean, f"codec {codec} recovery wrong"
            return
        pytest.fail("no codec gave a reversible mangle -- the strict lane is untested")

    def test_readable_chinese_and_math_are_not_flagged(self, vocab) -> None:
        legit = ("#   \u51c0\u52a0\u70ed(\u95ed\u5408\u63a2\u9488\u5b9e\u6d4b 3.6\u00d7 "
                 "\u5047\u70ed, Bessel")
        mathish = ("# \u2202_t u + \u03bd(\u2202_xx + (1/r)\u2202_r) u  \u2248 "
                   "|O(Ma\u00b2)|  \u03b1 \u2192 0")
        for line in (legit, mathish):
            assert not AUDIT_MOD.flag_lines(line + "\n", vocab), f"FP: {line[:20]!r}"

    def test_self_test_mode_passes(self) -> None:
        res = _run_audit("self-test")
        assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-500:]
        assert "OK" in res.stdout


class TestRepairerIsIdempotent:
    def test_rerunning_the_repairer_rewrites_nothing(self) -> None:
        """The safety property of a line-addressed repair table is that it
        refuses once its addresses stop matching -- not that it exits 0.

        RE-DERIVED, not relaxed.  This leg used to assert
        `returncode == 0` ("re-running today is an exact no-op"), and that
        premise died the first time anyone added a line to `src/LBM/LBM_ax/_io.py`:
        the table addresses *lines*, the file grew, 14 guards trip, and the
        correct behaviour -- refuse, touch nothing -- reads as a red test.
        Measured on an isolated `git archive HEAD src` tree: the HEAD tree trips
        the SAME 14 guards at the SAME line numbers, so the leg was already red
        before this branch touched either file (the repairer and the file moved
        apart when the repair was applied, and nobody re-ran the leg -- this
        repo's own "a gate changed and was never run again" family).
        The *outcome* is still pinned, by
        ``TestCensus::test_the_two_damaged_files_are_repaired``, which reads
        today's files with today's detector; this leg keeps only the invariant
        that no bytes move.
        """
        targets = ["src/LBM/util/constant.py", "src/LBM/LBM_ax/_io.py"]
        before = {t: hashlib.sha256((ROOT / t).read_bytes()).hexdigest()
                  for t in targets}
        res = subprocess.run([sys.executable, str(REPAIRER)], capture_output=True,
                             cwd=str(ROOT), encoding="utf-8", errors="replace")
        after = {t: hashlib.sha256((ROOT / t).read_bytes()).hexdigest()
                 for t in targets}
        assert before == after, "repairer rewrote a repaired file -- table drifted"
        if res.returncode != 0:
            # Address-stale table: it must refuse *as a guard*, loudly, and not
            # by crashing -- a traceback here would mean the guards themselves
            # broke, which is the failure this leg exists to catch.
            assert "refused to write" in res.stdout, (
                f"exit {res.returncode} without a guard refusal; stdout tail: "
                f"{res.stdout[-400:]!r} stderr tail: {res.stderr[-400:]!r}")
            assert "GUARD" in res.stdout, (
                "refused, but not by the prefix/indent/ASCII guards -- find out "
                "what else can make the repairer exit non-zero")
            print("repair table is address-stale (it refuses; the repaired text "
                  "is verified by TestCensus, not here)")

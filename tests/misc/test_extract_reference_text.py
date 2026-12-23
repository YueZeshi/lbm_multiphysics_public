"""Default-lane gate for the reference-PDF extraction instrument .

Why this file exists
--------------------
``docs/ref/`` holds eight axisymmetric-LBM PDFs that every tool in this repository is
blind to: the generic document reader refuses them ("PDF is password-protected"), so the
literature we cite cannot be grepped and no text gate can see it.  Two of those papers
(Rong-Guo-Chai-Shi, IJHMT 53 (2010) 5519-5527; Liu-He-Li, arXiv:1409.5929) answer the
exact problem this branch has been re-deriving from scratch -- axisymmetric thermal flow
in porous media -- and went unread for their whole time on the shelf.
``scripts/experiments/extract_reference_text.py`` reads them with MuPDF (which serves user-level
content of a permissions-encrypted file without any password); this gate keeps that instrument
honest in the two ways this repository has learned to demand:

(A) it must certify that it READ the corpus, and every failure verdict it claims to
    distinguish must be planted and observed, not assumed (the "a gate that never fires
    is worse than no gate" family: ``has NO TEETH`` / ``NO-VERDICT`` / A15);

(B) the sentences this repository quotes from the shelf must be findable in the shelf --
    a citation to a PDF that no tool can open is unfalsifiable prose.  Group B is the
    first mechanism in this repo that can check a literature claim at all, and it comes
    with a discriminator pair so the finder is provably not always-true.

Environment note (do not read SKIP as green): ``pymupdf`` is NOT in the declared
dependency groups of ``pyproject.toml`` -- it is present in this machine's ``.venv`` only.
The whole module therefore skips with a named message unless it is installed; making the
instrument permanent means declaring it, which is the user's dependency-envelope call
(recorded in
section 5).

Shelf availability (AGENTS R77): the PDFs under ``docs/ref/`` are literature and are
**never committed** -- ``.gitignore:98-99`` ignores ``ref/``, so a fresh clone has no
shelf at all (this checkout has no ``docs/ref/`` directory).  The shelf-dependent legs
therefore SKIP with a named reason when the shelf is absent: a skip is not "the
instrument passed", it means "this checkout cannot run the instrument against the
corpus".  The instrument's own mechanics -- verdict paths, the ``NO TEETH`` exit, the
``--check`` split -- are planted on synthetic PDFs and always run, and the denominator
legs keep their teeth whenever a shelf IS present (including a partially restored one).

Extraction lossiness (why group B matches prose, not formulas): MuPDF returns the real
Unicode, and for THIS publisher that means typographic ligatures (U+FB01/02/03 -- "fi",
"fl", "ffi") inside ordinary words, plus en dashes.  ``_readable()`` unfolds them with
NFKD, drops soft hyphens, collapses whitespace and rejoins hyphenated line breaks; after
that the patterns are plain prose.  The EQUATION font is a different matter: its operator
glyphs come back mapped to unrelated letters (U+00F0, U+00FE, U+00DE, U+00BC standing for
brackets and operators), so formula regions are unreadable rather than merely odd.  Undoing
that needs the font's actual CMap, and guessing characters into a quotation is exactly what
this repo's mojibake rule forbids -- so a formula-only claim stays a hand-checked quotation
in the report, and group B pins only what the extractor can be trusted with.
"""
from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

pytest.importorskip(
    "pymupdf",
    reason="pymupdf is not a declared dependency of this repo (see module docstring); "
           "SKIP here is NOT the instrument passing",
)

import extract_reference_text as ex  # noqa: E402

REF_DIR = _ROOT / "docs" / "ref"

# The shelf this branch actually cites.  Naming the files (rather than globbing) is what
# turns "the finder found nothing" into a loud failure: a renamed or deleted PDF must not
# be able to make group B vacuously green.
RONG = "1-s2.0-S0017931010003728-main.pdf"
LIU = "arxiv-1409.5929.pdf"


def _readable(path: Path) -> str:
    """Text a citation lookup can actually match against (see module docstring)."""
    t = unicodedata.normalize("NFKD", path.read_text(encoding="utf-8"))
    t = t.replace("\u00ad", "")
    t = re.sub(r"\s+", " ", t)
    return re.sub(r"-\s+(?=[a-z])", "", t)


def _shelf_pdfs() -> list[Path]:
    return sorted(REF_DIR.glob("*.pdf"))


def _require_shelf() -> list[Path]:
    """Skip (not pass) when this checkout has no local PDF shelf.

    The PDFs are literature: ``.gitignore:99`` ignores ``ref/`` and AGENTS R77 says they
    are local-only, so a fresh clone legitimately has nothing under ``docs/ref/``.  The
    reason names the rule so a reader cannot mistake the skip for green.
    """
    pdfs = _shelf_pdfs()
    if not pdfs:
        pytest.skip(
            f"no PDFs under {REF_DIR} -- the literature shelf is local-only "
            "(.gitignore:99 ignores ref/; AGENTS R77: PDFs are never committed). "
            "Restore the cited papers on a machine that owns the shelf; SKIP here "
            "is NOT the instrument passing."
        )
    return pdfs


def _cited_text(shelf: dict, name: str) -> str:
    """Readable text of one cited paper, or skip when that file is not on the shelf."""
    if name not in shelf:
        pytest.skip(
            f"{name} is not on the local PDF shelf ({REF_DIR}); it is gitignored "
            "(.gitignore:99) per AGENTS R77, so restore it locally to run this leg"
        )
    return shelf[name][1]


@pytest.fixture(scope="module")
def shelf(tmp_path_factory):
    """Extract every PDF on the shelf once, into a scratch dir (never into docs/ref)."""
    _require_shelf()
    out = tmp_path_factory.mktemp("shelf")
    texts = {}
    for pdf in _shelf_pdfs():
        status, chars = ex.extract(pdf, out)
        text = _readable(out / (pdf.stem + ".txt")) if status == "ok" else ""
        texts[pdf.name] = (status, text, chars)
    return texts


class TestTheInstrumentReadsItsShelf:
    def test_the_shelf_is_not_empty(self):
        """Denominator leg: 0 files read must never be reportable as 'all clean'.

        On a checkout without the local shelf this skips (AGENTS R77), it does not pass.
        """
        n = len(_require_shelf())
        assert n >= 8, f"only {n} PDF(s) found under {REF_DIR} -- the gate read nothing"

    def test_the_shelf_is_permissions_encrypted_not_password_protected(self):
        """Doc-honesty leg for the mechanism the instrument's docstring states.

        Measured: all eight files report ``needs_pass == 0`` (owner/permissions
        encryption with an EMPTY user password), so the instrument's ``authenticate("")``
        branch is never reached for them -- what beats the document reader's refusal is MuPDF's
        policy, not a password.  The first write-up of this finding claimed the opposite causal
        story ("an empty password decrypts them"); this leg is what stops that sentence from
        coming back, and it will also go red honestly if someone adds a truly locked PDF.
        """
        pymupdf = pytest.importorskip("pymupdf")
        pdfs = _require_shelf()  # skip on a shelf-less checkout instead of looping zero times
        locked = []
        for pdf in pdfs:
            doc = pymupdf.open(pdf)
            try:
                if doc.needs_pass:
                    locked.append(pdf.name)
            finally:
                doc.close()
        assert not locked, f"these shelf files really do require a password: {locked}"

    def test_every_pdf_on_the_shelf_yields_searchable_text(self, shelf):
        bad = {name: shelf[name][0] for name in shelf if shelf[name][0] != "ok"}
        assert not bad, f"these shelf PDFs did not extract: {bad}"
        assert len(shelf) >= 8, f"only {len(shelf)} shelf PDF(s) walked -- the gate read too little"

    def test_the_two_papers_this_branch_cites_are_on_the_shelf(self, shelf):
        missing = [n for n in (RONG, LIU) if n not in shelf]
        assert not missing, f"cited file(s) absent from {REF_DIR}: {missing}"

    def test_every_extraction_is_above_the_floor(self, shelf):
        """Status alone is not enough: 'ok' means '>= MIN_CHARS real characters'.

        The floor is what separates a text layer from a scanned-image PDF -- the latter
        would report a handful of characters and still be 'extracted'.
        """
        thin = {name: rec[2] for name, rec in shelf.items() if rec[2] < ex.MIN_CHARS}
        assert not thin, f"extracted but too thin to cite: {thin}"

    def test_a_pdf_without_text_is_reported_empty_not_ok(self, tmp_path):
        """Planted, not assumed: the MIN_CHARS floor must actually bite."""
        pymupdf = pytest.importorskip("pymupdf")
        doc = pymupdf.open()
        doc.new_page()
        doc.new_page()
        blank = tmp_path / "blank.pdf"
        doc.save(blank)
        doc.close()
        status, chars = ex.extract(blank, tmp_path / "out")
        assert status == "empty", (status, chars)
        assert chars < ex.MIN_CHARS

    def test_a_locked_pdf_is_reported_needs_password_not_ok(self, tmp_path):
        """The other verdict path, also planted.

        Nothing on our shelf reaches this branch (see the needs_pass leg above): it is the
        genuinely-password-guarded family, and the instrument's value is that it can tell the
        two apart instead of reporting a refusal as an extraction.
        """
        pymupdf = pytest.importorskip("pymupdf")
        doc = pymupdf.open()
        doc.new_page().insert_text((72, 72), "hello world " * 900)
        locked = tmp_path / "locked.pdf"
        doc.save(locked, encryption=pymupdf.PDF_ENCRYPT_AES_128,
                 user_pw="not-the-empty-string", owner_pw="not-the-empty-string")
        doc.close()
        status, chars = ex.extract(locked, tmp_path / "out")
        assert status == "needs-password", (status, chars)

    def test_an_empty_shelf_refuses_to_pass(self, tmp_path, monkeypatch, capsys):
        """NO TEETH: the instrument must not turn 'read nothing' into exit 0."""
        empty = tmp_path / "ref"
        empty.mkdir()
        monkeypatch.setattr(sys, "argv", ["extract_reference_text.py",
                                          "--ref-dir", str(empty),
                                          "--out", str(tmp_path / "out")])
        rc = ex.main()
        printed = capsys.readouterr().out
        assert rc == 1, printed
        assert "NO TEETH" in printed

    def test_check_flag_is_red_while_plain_run_is_not(self, tmp_path, monkeypatch, capsys):
        """The two modes must differ by exactly one thing: the exit code.

        A planted broken PDF has to be reported in both modes and only fatal in --check;
        if --check ever stops propagating, the pre-flight use of this tool is decoration.
        """
        pymupdf = pytest.importorskip("pymupdf")
        ref = tmp_path / "ref"
        ref.mkdir()
        doc = pymupdf.open()
        doc.new_page()
        doc.save(ref / "blank.pdf")
        doc.close()
        out = str(tmp_path / "out")
        for check, expected in ((False, 0), (True, 1)):
            argv = ["extract_reference_text.py", "--ref-dir", str(ref), "--out", out]
            if check:
                argv.append("--check")
            monkeypatch.setattr(sys, "argv", argv)
            rc = ex.main()
            printed = capsys.readouterr().out
            assert rc == expected, (argv, rc, printed)
            assert "UNEXTRACTED" in printed, printed


class TestTheCitationsAreInTheText:
    """Every string here is one this branch's report attributes to a named paper."""

    def test_rong_names_radius_dependent_tau_as_the_defect_to_avoid(self, shelf):
        # task #10 / the MRT矩空间挂账: our strict format carries cs^2/(2 r_lu) terms,
        # and this is the published statement that radius-dependent relaxation is the
        # thing a good axisymmetric model should not do.
        assert re.search(r"dimensionless relaxation time is dependent on the radius",
                         _cited_text(shelf, RONG)), "the quoted intro sentence is not in the text"

    def test_rong_names_gradient_bearing_sources_as_the_other_defect(self, shelf):
        assert re.search(r"source terms? contain[^.]{0,160}gradient terms",
                         _cited_text(shelf, RONG)), "the quoted gradient sentence is not in the text"

    def test_rong_keeps_the_standard_d2q9_weights(self, shelf):
        """The B1 finding, stated in the paper rather than in my paraphrase.

        Rong's temperature/porosity coupling does NOT touch the weights (xi = 4/9, 1/9,
        1/36), which is what TDW's degenerate rest weight (w0 = 1 - 5 theta/9 -> 0 at
        theta -> 1.8) would be avoiding.  Pinning the weights is the part a text gate can
        reach; the porosity's position in the quadratic coefficient is a formula and is
        quoted by hand in the report.
        """
        assert re.search(r"weight coefficients with x0\s*=\s*4/9.{0,60}1/\s*36",
                         _cited_text(shelf, RONG)), "the D2Q9 weight statement is not in the text"

    def test_rong_prints_the_average_nusselt_comparison_table(self, shelf):
        """The absolute validation leg of report section 4.2 has real numbers behind it."""
        text = _cited_text(shelf, RONG)
        assert "Comparisons of the average Nusselt numbers" in text
        # the Ra* = 2000 row: literature numerical / experiment / present
        for value in ("23.04", "23.71", "23.29"):
            assert value in text, f"Nu table value {value} missing"

    def test_liu_states_gradient_free_moment_space_sources(self, shelf):
        text = _cited_text(shelf, LIU)
        assert ("source terms of the model are simple and contain no velocity "
                "and temperature gradient terms") in text
        assert "in the moment space" in text
        assert re.search(r"generalized axisymmetric Navier-Stokes equations.{0,120}"
                         r"correctly recovered", text), "the recovery claim is not there"

    def test_liu_is_the_brinkman_forchheimer_lte_model_we_claimed(self, shelf):
        text = _cited_text(shelf, LIU)
        assert "Brinkman-Forchheimer-extended Darcy" in text
        assert "local thermal equilibrium" in text
        assert "D2Q9 MRT-LB equation" in text and "D2Q5" in text

    def test_the_finder_discriminates(self, shelf):
        """Teeth for group B: the patterns must be able to MISS.

        Two directions, both observed on the real shelf rather than invented: a sentence
        only ONE of the papers contains must miss the other, and a sentence NEITHER
        contains must miss both (an 'always true' finder would pass every leg above).
        """
        rong, liu = _cited_text(shelf, RONG), _cited_text(shelf, LIU)
        claim = "dimensionless relaxation time is dependent on the radius"
        assert re.search(claim, rong) and not re.search(claim, liu)
        never = "variable speed of sound is introduced by deforming the weights"
        assert not re.search(never, rong), "the finder cannot fail -- it is vacuous"
        assert not re.search(never, liu), "the finder cannot fail -- it is vacuous"

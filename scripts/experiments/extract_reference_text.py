"""Extract searchable text from the PDFs in ``docs/ref`` (our own papers are unreadable to our tools).

Role: the reference PDFs we keep are publisher-encrypted, and the document reader available to
our tools refuses them outright ("PDF is password-protected"), so the literature this repository
cites is invisible to grep, to AST/text gates, and to any agent that reads with the standard tool
-- which is how a paper already on the shelf (`1-s2.0-S0017931010003728`, axisymmetric THERMAL
flow through POROUS media -- our own problem) went unread for a year while the coupling it solves
was being re-derived from scratch.

MECHANISM, measured on this shelf rather than inherited from the refusal message :
every one of the eight files is **owner/permissions-encrypted with NO user password**
(`doc.needs_pass == 0`; `authenticate("")` is not required to read the text).  So what fixes the
refusal is MuPDF's policy (it serves user-level content of a permissions-encrypted file), not a
password.  The ``needs_pass`` branch below is therefore a FALLBACK for the genuinely
password-guarded case -- a file whose user password happens to be empty -- and the gate
`tests/misc/test_extract_reference_text.py` plants one of each family so that both verdicts
(``needs-password`` and ``ok``) are observed rather than assumed.

Callers: manual, before mining a reference; and `--check` from a pre-flight if we ever decide the
text siblings should be tracked.

    .venv/Scripts/python.exe scripts/experiments/extract_reference_text.py                 # -> _tmp/ref_txt
    .venv/Scripts/python.exe scripts/experiments/extract_reference_text.py --out docs/ref/text
    .venv/Scripts/python.exe scripts/experiments/extract_reference_text.py --check

Output is NOT tracked by default (`_tmp/` is gitignored): committing publisher text is the user's
call, and the repo currently tracks exactly one such sibling (``PhysRevE.79.046708-...txt``).
Whether to promote the whole set is recorded as a decision item in
 section 5.

Console output stays ASCII: the judgement console on this machine is GBK and a non-encodable title
character would raise AFTER all the work is done (the recorded ``_gbk_print_scan`` family). Paper
titles therefore get transcoded with ``errors="replace"`` -- the file contents are untouched UTF-8.
"""
from __future__ import annotations

import argparse
from pathlib import Path

try:
    import pymupdf  # PyMuPDF >= 1.24
except ImportError:                      # pragma: no cover - old alias
    import fitz as pymupdf

ROOT = Path(__file__).resolve().parents[2]
MIN_CHARS = 2000          # a real paper is far above this; below it the extraction is broken


def _ascii(s: str) -> str:
    return s.encode("ascii", "replace").decode("ascii")


def extract(pdf: Path, out_dir: Path) -> tuple[str, int]:
    """(status, chars). status is one of ok / needs-password / empty / error:<kind>."""
    doc = pymupdf.open(pdf)
    try:
        if doc.needs_pass and not doc.authenticate(""):
            return "needs-password", 0
        text = "\n".join(page.get_text() for page in doc)
    finally:
        doc.close()

    chars = len(" ".join(text.split()))
    if chars < MIN_CHARS:
        return "empty", chars
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / (pdf.stem + ".txt")).write_text(text, encoding="utf-8")
    return "ok", chars


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref-dir", default=str(ROOT / "docs" / "ref"))
    ap.add_argument("--out", default=str(ROOT / "_tmp" / "ref_txt"),
                    help="where the .txt siblings go (default: _tmp, which is NOT tracked)")
    ap.add_argument("--check", action="store_true",
                    help="report only: non-zero exit if any PDF cannot be extracted")
    args = ap.parse_args()

    ref = Path(args.ref_dir)
    pdfs = sorted(ref.glob("*.pdf"))
    if not pdfs:
        print(f"NO TEETH: no PDFs found under {ref} -- nothing was read")
        return 1

    bad = []
    for pdf in pdfs:
        out_dir = Path(args.out)
        try:
            status, chars = extract(pdf, out_dir)
        except Exception as exc:                                   # noqa: BLE001
            status, chars = f"error:{type(exc).__name__}", 0
        title = " ".join(pdf.stem.split())[:64]
        print(f"  {status:<16} chars={chars:>7}  {_ascii(title)}")
        if status != "ok":
            bad.append(pdf.name)

    tracked_already = sorted(p.name for p in ref.glob("*.txt"))
    print(f"pdfs={len(pdfs)}  failures={len(bad)}  text siblings already beside the PDFs: "
          f"{len(tracked_already)}  out={args.out}")
    if bad:
        print("UNEXTRACTED: " + ", ".join(_ascii(n) for n in bad))
        return 1 if args.check else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

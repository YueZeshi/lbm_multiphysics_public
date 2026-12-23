"""Document hygiene scan: markdown table consistency, repeated paragraph blocks,
and leftover fill-in placeholders.

Role:
    Guards the experiment reports in this campaign against the three editing
    faults that actually happened while writing
    ``:

    1. **A split table.**  A markdown row edited with a trailing-newline-only
       `old_string` silently joins two rows into one, producing a row with more
       pipes than its header.  The renderer does not complain; the artefact just
       looks wrong.  (Happened twice: the `park6comsol --strict` row, and an
       escaped-pipe fragment.)
    2. **A duplicated paragraph.**  A re-inserted block whose `old_string` was
       already present.  Nothing in the build fails; the reader reads the same
       claim twice and cannot tell which copy is current.  (Happened twice: a
       repeated `## §5 Results` heading and a repeated "sharpest tension"
       paragraph in §6.)
    3. **An unfilled placeholder.**  `<!-- NAME -->` left behind after the data
       it was waiting for landed.

    Checks 1 and 2 are deliberately structural, not semantic: they cannot tell
    whether a sentence is *true*, only whether the document is shaped the way a
    reader will assume.  Check 3 is the only one that needs a convention, and the
    convention is the HTML-comment form.

Callers:
    Run by hand before an experiment report is quoted or committed:

        .venv/Scripts/python.exe scripts/experiments/doc_hygiene_scan.py <doc.md> ...

    `--self-test` runs the synthetic fixtures that prove each check fires; it is
    the reason a clean reading means something.  Exit 0 = clean, 1 = a finding,
    2 = NO TEETH (nothing was read -- the failure mode this repository keeps
    re-learning: a green verdict printed by a scan that examined nothing).

    Output is ASCII only, because the native Windows console is GBK and a
    non-encodable character in a verdict print kills the run after all the work
    is done.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

PLACEHOLDER = re.compile(r"<!--\s*([A-Za-z0-9_.\- ]{2,60}?)\s*-->")


def strip_code(text: str) -> str:
    """Remove inline ``code`` spans and fenced blocks, whose pipes are not table pipes."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return re.sub(r"`[^`\n]*`", "", text)


def table_findings(lines: list[str]) -> list[str]:
    """Contiguous pipe-row blocks whose rows disagree on their pipe count."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].lstrip().startswith("|"):
            j = i
            while j < len(lines) and lines[j].lstrip().startswith("|"):
                j += 1
            counts = [lines[k].count("|") for k in range(i, j)]
            if len(set(counts)) > 1:
                common = max(set(counts), key=counts.count)
                bad = [i + n + 1 for n, c in enumerate(counts) if c != common]
                out.append(
                    "table block at line %d: %d row(s) disagree with the block's "
                    "%d-pipe shape -> line(s) %s"
                    % (i + 1, len(bad), common, ", ".join(str(b) for b in bad))
                )
            i = j
        else:
            i += 1
    return out


def duplicate_findings(lines: list[str]) -> list[str]:
    """A non-blank block immediately repeated -- inside itself, or as the next block.

    Both forms have occurred.  The blank-line-separated form is the one a
    re-inserted paragraph produces, and a detector that only looked inside a
    single contiguous block reported a clean document while the duplicate sat
    there (caught by `--self-test`, which is why the fixtures exist).
    """
    out: list[str] = []
    i = 0
    while i < len(lines):
        if not lines[i].strip():
            i += 1
            continue
        j = i
        while j < len(lines) and lines[j].strip():
            j += 1
        block = [ln.rstrip() for ln in lines[i:j]]
        n = len(block)

        hit: tuple[int, int] | None = None
        # (a) the repeat follows inside the SAME contiguous block
        for k in range(max(1, n // 3), n // 2 + 1):
            if block[:k] == block[k:2 * k]:
                hit = (k, i + k + 1)
                break
        # (b) the repeat is the NEXT block (one or more blank lines between copies)
        if hit is None:
            m = j
            while m < len(lines) and not lines[m].strip():
                m += 1
            nxt = [ln.rstrip() for ln in lines[m:m + n]]
            if len(nxt) == n and nxt == block:
                hit = (n, m + 1)

        if hit is not None:
            k, where = hit
            out.append(
                "repeated block at line %d: line %d repeats it verbatim (%d line(s))"
                % (i + 1, where, k)
            )
        i = j
    return out


def placeholder_findings(text: str) -> list[str]:
    seen: dict[str, int] = {}
    for m in PLACEHOLDER.finditer(text):
        name = m.group(1)
        seen[name] = seen.get(name, 0) + 1
    return [
        "placeholder still present: <!-- %s --> x%d" % (name, n)
        for name, n in sorted(seen.items())
    ]


def scan(path: Path) -> tuple[list[str], int]:
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    body = strip_code(text)
    findings = (
        table_findings(strip_code("\n".join(lines)).splitlines())
        + duplicate_findings(lines)
        + placeholder_findings(body)
    )
    return findings, len(lines)


def self_test() -> int:
    """Each check must fire on a fixture that breaks it and stay quiet otherwise."""
    ok_table = "| a | b |\n|---|---|\n| 1 | 2 |\n"
    bad_table = "| a | b |\n|---|---|\n| 1 | 2 | 3 |\n"
    dup = "alpha\nbeta\ngamma\n\nalpha\nbeta\ngamma\n"
    uniq = "alpha\nbeta\ngamma\n\ndelta\n"
    code_pipes = "| a | b |\n|---|---|\n| `x | y` | 2 |\n"
    ph = "text\n<!-- TODO -->\n"

    cases = [
        ("clean table has no finding", ok_table, False, "table"),
        ("split table fires", bad_table, True, "table"),
        ("pipes inside code spans are ignored", code_pipes, False, "table"),
        ("repeated block fires", dup, True, "dup"),
        ("distinct blocks do not fire", uniq, False, "dup"),
        ("placeholder fires", ph, True, "ph"),
        ("no placeholder does not fire", uniq, False, "ph"),
    ]
    failed = 0
    for name, text, want, kind in cases:
        lines = text.splitlines()
        body = strip_code(text)
        if kind == "table":
            got = bool(table_findings(body.splitlines()))
        elif kind == "dup":
            got = bool(duplicate_findings(lines))
        else:
            got = bool(placeholder_findings(body))
        verdict = "ok " if got == want else "FAIL"
        if got != want:
            failed += 1
        print("  [%s] %s (expected %s, got %s)" % (verdict, name, want, got))
    print("  self-test: %d case(s), %d failure(s)" % (len(cases), failed))
    return 1 if failed else 0


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--self-test"]
    if "--self-test" in argv:
        return self_test()
    if not args:
        print("usage: doc_hygiene_scan.py <doc.md> ... [--self-test]")
        return 2
    total, read, bad = 0, 0, 0
    for a in args:
        p = Path(a)
        if not p.is_file():
            print("MISSING: %s" % a)
            continue
        findings, nlines = scan(p)
        total += 1
        read = max(read, nlines)
        print("file: %s" % a)
        print("  lines=%d  findings=%d" % (nlines, len(findings)))
        for f in findings:
            print("  ! %s" % f)
        bad += len(findings)
    if total == 0 or read == 0:
        print("NO TEETH: nothing was readable (%d file(s), %d line(s))" % (total, read))
        return 2
    print("VERDICT: %s" % ("clean" if bad == 0 else "%d finding(s)" % bad))
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

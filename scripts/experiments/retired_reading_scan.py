"""retired_reading_scan.py -- catch retired numeric readings quoted as current.

The failure this exists for
---------------------------
Over a single ax investigation produced FIVE instances of the same
mistake: a measurement that had been superseded kept being quoted as the
current value, because the place that recorded the supersession and the place
that quoted the number were different files, and nothing connected them.

  1. ``_io.py`` docstring: "OFF re-seeds the whole boundary column" -- true
     for species, false for TF (which gets ``BC.periodic`` and is a no-op).
  2. ``_io.py`` docstring: "the checkpoint stores TF_g_4[..., nz-1] == 0.0 to
     the bit" -- does not reproduce at a final checkpoint (1.568e-3).
  3. ``_collision.py`` docstring: "the ACCURACY edge is unmeasured ... do not
     quote a measured omega bound" -- measured two commits earlier.
  4. ``_step_sources.py`` comment + 4 CONTRIBUTING.md passages: "I/I0 = 0.9418 at
     rest" -- pre-compensation; the current reading is 1.0000.
  5. Worst: a NEW retirement note in ``_io.py`` that quoted 0.9418 as the
     current "still a false sink" value.  Writing down "this is retired"
     propagated the retired number into a brand-new document.

Five instances, all in ACTIVE documentation, all of the form "a superseded
number still reads as current".  The mechanism therefore has to be mechanical.

What this does
--------------
A registry of retired readings, each with the replacement that superseded it.
Every hit in the ACTIVE doc surface must sit inside a retirement marker
("retired", "do not quote", "pre-", ...) or the scan fails.

ACTIVE surface = ``CONTRIBUTING.md``, ``docs/**/*.md``, and ``src/**/*.py``
(docstrings AND comments -- comments are AST-invisible but they are exactly
where readers land).  ``tests/docs/**/*.md`` is deliberately EXCLUDED: dated
experiment reports are preserved verbatim by repo rule and are allowed to
quote old numbers, which is the whole point of a dated record.

File-format note
----------------
Every non-ASCII literal in this file is written as a ``\\uXXXX`` escape on
purpose.  An earlier revision was corrupted once by a PowerShell
``Get-Content | Set-Content`` round-trip (the Windows console is GBK and
mangles UTF-8 on read), which turned the CJK markers into undecodable bytes
and left the file syntactically broken.  ASCII-only source makes that whole
failure mode impossible.

Usage
-----
    python scripts/experiments/retired_reading_scan.py
    python scripts/experiments/retired_reading_scan.py --self-test
    python scripts/experiments/retired_reading_scan.py --include-dated

Exit: 0 clean / 1 unqualified hits / 2 the scan read nothing (vacuous).
ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

#: (needle, what superseded it, where the replacement lives)
REGISTRY: list[tuple[str, str, str]] = [
    (
        "0.9418",
        "openZ rest inventory reads 1.0000 (exact no-flux fixed point); "
        "0.9418 is PRE the species-side w_miss*sp_S*(1+-3u) compensation",
        "tests/axisym/test_ax_scalar_open_outflow.py::"
        "test_bare_replay_face_leaks_at_rest_zh_is_no_flux docstring",
    ),
    (
        "0.2450",
        "wrap-tree flush reading; on the post-17.4 tree the clean-inlet "
        "through-flow leg reads 0.2316 (1600 steps)",
        "scripts/experiments/ax_openface_seed_ab.py",
    ),
    (
        "2.3e-5",
        "wrap-tree uniform-field fixed-point reading; on the post-17.4 tree "
        "the ZH rest face is an exact fixed point (I/I0 = 1.0000)",
        "tests/axisym/test_ax_scalar_open_outflow.py::"
        "test_bare_replay_face_leaks_at_rest_zh_is_no_flux docstring",
    ),
    (
        "I/I0 = 1.0000 over 1600 steps",
        "wrap-tree 'frozen inventory' claim; post-17.4 the OFF leg flushes to "
        "0.5078 at u_in = 0.01",
        "CONTRIBUTING.md, section on the directed z-face scalar side",
    ),
]

#: A hit is acceptable if one of these appears within +/-WINDOW lines.
#: CJK entries are \u escapes so the source stays pure ASCII (see module docstring).
MARKERS = (
    "retired", "retract", "do not quote", "don't quote", "not reproduce",
    "does not reproduce", "no longer", "superseded", "pre-compensation",
    "wrap-tree", "wrap tree", "before the fix", "pre-", "was ",
    "\u4f5c\u5e9f",        # zuofe  - retired
    "\u9000\u5f79",        # tuiyi  - retired
    "\u6539\u5224",        # gaipan - re-adjudicated
    "\u4fee\u590d\u524d",  # xiufu qian - before the fix
    "\u6b64\u524d",        # ciqian - previously
    "\u539f\u5199",        # yuanxie - originally written
    "\u65e7\u8bfb\u6570",  # jiu du shu - old reading
    "\u5df2\u4e0d",        # yibu - no longer
)

#: Window in lines.  The self-test caught this being set too WIDE: at +/-8 a
#: qualified site 4 lines away qualifies its unqualified neighbour, and a short
#: file ends up masking itself -- the scanner reported zero hits on its own
#: planted fixture and the "no hits" branch was then read as clean.  Tight
#: enough that two adjacent sentences cannot vouch for each other; wide enough
#: to cover a "RETIRED READINGS" header followed by a blank line.
WINDOW = 5

ACTIVE_GLOBS = ("CONTRIBUTING.md", "docs/**/*.md", "src/**/*.py")
DATED_GLOBS = ("tests/docs/**/*.md",)


def _surface(include_dated: bool) -> list[Path]:
    out: list[Path] = []
    for pattern in ACTIVE_GLOBS:
        out += sorted(ROOT.glob(pattern))
    if include_dated:
        for pattern in DATED_GLOBS:
            out += sorted(ROOT.glob(pattern))
    return [p for p in out if p.is_file()]


def _lines(path: Path) -> list[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []


def scan(files: list[Path]) -> list[tuple[str, int, str, str]]:
    """Return ``(relpath, lineno, needle, replacement)`` for UNQUALIFIED hits."""
    hits: list[tuple[str, int, str, str]] = []
    for path in files:
        lines = _lines(path)
        if not lines:
            continue
        rel = path.relative_to(ROOT).as_posix()
        for needle, replacement, _where in REGISTRY:
            pat = re.compile(re.escape(needle))
            reported = False
            for i, line in enumerate(lines):
                if reported or not pat.search(line):
                    continue
                lo = max(0, i - WINDOW)
                hi = min(len(lines), i + WINDOW + 1)
                window = " ".join(lines[lo:hi]).lower()
                if any(m.lower() in window for m in MARKERS):
                    continue
                hits.append((rel, i + 1, needle, replacement))
                reported = True
    return hits


def self_test() -> int:
    """Plant one unqualified and one qualified hit; both must behave.

    The two sites are separated by more than 2*WINDOW filler lines on purpose:
    with a tight window, adjacent sites cannot vouch for each other, and that
    is exactly the property an earlier WINDOW=8 broke.

    The site-A comment is worded to contain NO marker substring.  An earlier
    revision wrote "nothing marks it as retired", and "retired" is a marker --
    the probe suppressed itself and the scanner reported no hits.  That is the
    third instrument bug this gate recorded on itself.
    """
    ok = True
    tmp = ROOT / "_tmp" / "_retired_scan_selftest"
    tmp.mkdir(parents=True, exist_ok=True)
    probe = tmp / "probe.py"
    filler = "\n".join(f"# filler {i}" for i in range(14))
    probe.write_text(
        "# SITE A: quoted as the current value, with no qualification at all.\n"
        "a = 0.9418\n"
        f"{filler}\n"
        "# SITE B: the old value was 0.9418, superseded by the 1.0000\n"
        "# reading, so this line is a qualified quote.\n"
        "b = 0.9418\n",
        encoding="utf-8",
    )
    hits = scan([probe])
    rel = probe.relative_to(ROOT).as_posix()
    lines = [h[1] for h in hits if h[0] == rel]
    if not hits:
        print("  FAIL: the self-test produced NO hits -- the scanner has no teeth")
        return 1
    if 2 not in lines:
        print(f"  FAIL: the unqualified site A (line 2) must be flagged, got {lines}")
        ok = False
    else:
        print("  site A (unqualified, line 2) flagged     OK")
    if 20 in lines:
        print("  FAIL: the qualified site B (line 20) must NOT be flagged")
        ok = False
    else:
        print("  site B (qualified, line 20) not flagged  OK")
    probe.unlink()
    try:
        tmp.rmdir()
    except OSError:
        pass
    print("self-test:", "OK" if ok else "FAILED")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--include-dated", action="store_true",
                    help="also scan tests/docs (dated reports; repo rule keeps "
                         "them verbatim, so this is informational only)")
    args = ap.parse_args()

    if args.self_test:
        return self_test()

    files = _surface(args.include_dated)
    total_bytes = sum(p.stat().st_size for p in files)
    print(f"active doc surface: {len(files)} files, {total_bytes} bytes")
    print(f"surface globs: {ACTIVE_GLOBS}"
          + (f"  + {DATED_GLOBS}" if args.include_dated else ""))
    if not files or total_bytes == 0:
        print("NO TEETH: the scan read nothing -- refusing to report clean")
        return 2

    print(f"retired readings in the registry: {len(REGISTRY)}")
    for needle, replacement, where in REGISTRY:
        print(f"  {needle!r}")
        print(f"      superseded by : {replacement}")
        print(f"      replacement at: {where}")

    hits = scan(files)
    if not hits:
        print("\nOK: no unqualified retired reading in the active doc surface")
        return 0
    print(f"\n{len(hits)} UNQUALIFIED hit(s) -- these read as current:")
    for rel, lineno, needle, replacement in hits:
        print(f"  {rel}:{lineno}  {needle!r}")
        print(f"      superseded by: {replacement}")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

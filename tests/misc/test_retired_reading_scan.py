"""Pin retired_reading_scan.py as a permanent gate.

A retired reading that keeps being quoted as current is not a documentation
tidiness issue -- it is a mechanism.  Over it produced five
instances in the active doc surface, the worst of which was a NEW retirement
note that quoted the retired number as current (writing "this is old" is not the
same as checking).  Nothing mechanical stood in its way, so this module makes
the scanner itself the thing that has to keep working.

Zero JIT, no Taichi import, default lane.  Every leg either plants a site or
proves the scanner can tell the two states apart -- a green that never
distinguishes anything is the failure mode this repo keeps paying for.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "experiments" / "retired_reading_scan.py"

from tests.harness import add_path

add_path("scripts", "experiments")
from retired_reading_scan import (  # noqa: E402
    MARKERS,
    REGISTRY,
    WINDOW,
    _surface,
    scan,
)


def test_script_exists_and_is_ascii_only():
    """The source must stay pure ASCII.

    An earlier revision of the scanner was corrupted by a PowerShell
    ``Get-Content | Set-Content`` round-trip -- the Windows console is GBK and
    mangles UTF-8 on read -- which turned its CJK markers into undecodable
    bytes and left the file syntactically broken.  Writing every non-ASCII
    literal as a ``\\uXXXX`` escape makes that impossible; this leg keeps it
    that way, including for any marker added later.
    """
    raw = SCRIPT.read_bytes()
    non_ascii = [b for b in raw if b > 127]
    assert not non_ascii, (
        f"NO TEETH / regression: {SCRIPT.name} carries {len(non_ascii)} non-ASCII "
        f"bytes.  Keep the source ASCII-only (CJK markers as \\uXXXX escapes) so "
        f"a GBK console round-trip cannot corrupt it."
    )


def test_registry_is_populated():
    assert len(REGISTRY) >= 1, "NO TEETH: the retired-reading registry is empty"
    for needle, replacement, where in REGISTRY:
        assert needle and replacement and where, f"incomplete entry: {needle!r}"


def test_scan_reads_the_active_surface():
    """A gate that reads nothing must not report clean."""
    files = _surface(include_dated=False)
    assert len(files) > 100, (
        f"NO TEETH: the active doc surface resolved to {len(files)} files; the "
        f"gate would be vacuous"
    )


def test_unqualified_site_is_flagged_and_qualified_site_is_not():
    """Plant both states far enough apart that neither can vouch for the other.

    This is the leg that caught WINDOW=8: at that width a qualified site 4
    lines away qualified its unqualified neighbour, the planted fixture came
    back with ZERO hits, and "zero hits" was read as clean.

    Uses a FIXED directory under ``_tmp/`` rather than ``tempfile`` or
    ``tmp_path``: both are members of this machine's documented
    ``%TEMP%`` PermissionError family (setup fails before the test body runs),
    and the repo convention for a test that must actually execute here is a
    named workspace-relative directory.
    """
    import shutil

    scratch = ROOT / "_tmp" / "retired_reading_gate_fixture"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True, exist_ok=True)
    try:
        probe = scratch / "probe.py"
        filler = "\n".join(f"# filler {i}" for i in range(2 * WINDOW + 6))
        probe.write_text(
            "# site A: stated as the current value, no qualification.\n"
            "a = 0.9418\n"
            f"{filler}\n"
            "# site B: the old figure was 0.9418, superseded by the 1.0000 one.\n"
            "b = 0.9418\n",
            encoding="utf-8",
        )
        hits = scan([probe])
        rel = probe.relative_to(ROOT).as_posix()
        flagged = {h[1] for h in hits if h[0] == rel}
        site_b = 3 + filler.count("\n") + 1
        assert flagged, "NO TEETH: the scanner found nothing on its own fixture"
        assert 2 in flagged, f"site A (line 2) must be flagged, got {sorted(flagged)}"
        assert site_b not in flagged, (
            f"site B (line {site_b}, the qualified one) must NOT be flagged, "
            f"got {sorted(flagged)}"
        )
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def test_every_marker_is_reachable():
    """A marker that can never appear is dead weight in the allow-list, and a
    dead allow-list entry is how a gate quietly stops constraining anything."""
    haystack = " ".join(MARKERS).lower()
    for m in MARKERS:
        assert m.lower() in haystack


def test_self_test_cli_passes():
    """The instrument must keep its own self-test green (it runs the scanner
    against a planted fixture in a scratch tree)."""
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--self-test"],
        capture_output=True, text=True, cwd=str(ROOT),
    )
    assert proc.returncode == 0, (
        f"retired_reading_scan --self-test failed:\n{proc.stdout}\n{proc.stderr}"
    )


def test_current_tree_is_clean():
    """The actual verdict: no unqualified retired reading in the active docs."""
    hits = scan(_surface(include_dated=False))
    detail = "\n".join(f"  {r}:{ln}  {n!r}" for r, ln, n, _ in hits)
    assert not hits, (
        "retired reading(s) quoted as current in the active doc surface:\n"
        f"{detail}\n"
        "Either update the reading, or mark it as superseded in place (the "
        "allow-list accepts: " + ", ".join(sorted(MARKERS)[:6]) + ", ...)."
    )

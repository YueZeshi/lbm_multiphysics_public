"""Archived anchors must record the code tree they were produced on.

The repo rule already says it: any bitwise / reproducibility claim is bound to a
code tree commit.  Four benchmark archives break that rule -- they record the
config, the grid and the step count but NOT the commit, so a leg run on today's
tree looks like the same leg as long as the yaml is unchanged.

The case this round actually hit: the 688 K archive was produced at c772e9b5, and
develop then landed e770e7f2 (gas-side heat capacity must multiply by porosity
eps).  Archived te50 = 273.21 s against a fresh post-fix te50 = 263.27 s looks like
a 3.6 % discrepancy to explain; it is entirely a different code tree.  The tell was
that te90 (insensitive to the gas-side capacity) agreed to 0.15 % while te50 and
te10 did not.

KNOWN_UNPROVENANCED lists the archives that predate this rule.  They are recorded,
not hidden.  Two legs keep the list honest: the main one guards every archive NOT
on the list, and test_the_registered_debt_list_is_still_accurate removes an entry
the moment its file gains a commit, so the list cannot rot into a permanent
exemption.
"""
from __future__ import annotations

import pathlib
import re

REPO = pathlib.Path(__file__).resolve().parents[2]
ARCHIVE_DIR = REPO / 'data' / 'benchmark'

# Archives that publish numeric anchors without naming a commit.
# Registered debt: each entry needs a provenance line added by hand.
KNOWN_UNPROVENANCED = {
    'ax688_ofalign_run_2026-10-12/README.md',
    'ax_macro_tga_legs/h300_exp_vs_of_2026-10-03/README.md',
    'ax_macro_tga_legs/h300_solid_alpha_2026-10-03/README.md',
    'ax_macro_tga_legs/tube300_dry_ladder_2026-10-01/README.md',
}


def _candidate_readmes():
    if not ARCHIVE_DIR.is_dir():
        return []
    return sorted(ARCHIVE_DIR.rglob('README.md'))


def test_new_benchmark_readme_records_a_commit():
    """Each archive README must name the commit it was produced at."""
    if not ARCHIVE_DIR.is_dir():
        return
    missing = []
    for p in _candidate_readmes():
        rel = p.relative_to(ARCHIVE_DIR).as_posix()
        if rel in KNOWN_UNPROVENANCED:
            continue
        text = p.read_text(encoding='utf-8', errors='replace')
        if not re.search(r'(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])', text):
            missing.append(rel)
    assert not missing, (
        'benchmark archive README(s) publish numeric anchors but name no commit,'
        ' so they cannot be compared against a fresh leg honestly: %s' % missing)


def test_the_registered_debt_list_is_still_accurate():
    """A listed archive must still exist and must still lack a commit."""
    if not ARCHIVE_DIR.is_dir():
        return
    for rel in sorted(KNOWN_UNPROVENANCED):
        p = ARCHIVE_DIR / rel
        assert p.is_file(), 'registered entry no longer exists: %s' % rel
        text = p.read_text(encoding='utf-8', errors='replace')
        assert not re.search(r'(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])', text), (
            '%s now records a commit -- drop it from KNOWN_UNPROVENANCED so the'
            ' main leg starts guarding it again' % rel)


def test_the_gate_has_teeth_a_stripped_readme_is_caught():
    """A README with no hash anywhere must be reported as missing."""
    nl = chr(10)
    stripped = '# Leg' + nl + nl + '240000 steps, 54x300, arch cpu.' + nl + 'te10 = 402.25 s' + nl
    assert not re.search(r'(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])', stripped)
    good = '# Leg' + nl + nl + 'produced at c772e9b5, 240000 steps.' + nl
    assert re.search(r'(?<![0-9a-f])[0-9a-f]{7,40}(?![0-9a-f])', good)

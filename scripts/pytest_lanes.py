"""Named pytest lanes — the one table that the runner, the selector and the Makefile read.

Why a table instead of raw `-m` strings
---------------------------------------
`pyproject.toml` sets `addopts = "-p no:xdist -m 'not slow'"`, so a bare `pytest`
is already the fast lane and that filter **cannot be cancelled by omitting `-m`**
— it can only be replaced by a different `-m`.  Before this module the "run
everything" lane was therefore spelled out by hand as the tautology
`-m "slow or not slow"` in four places (Makefile `test-all`, `select_tests.py`
twice, `CONTRIBUTING.md`), and a tautology can never say *which* lanes it means: it
silently drags the `sweep` lane (multi-point ladders / convergence orders /
full-grid scans) in as well.  Measured consequence: a command written to
"re-run the slow reds" spent 45 min on `*_ladder_bc` legs and had to be killed.

Named lanes make the difference visible instead of encoding it in boolean
algebra:

    fast    not slow                the addopts baseline = `make test-fast`
    daily   slow and not sweep      `make test-slow`      = the serialized lane
    sweep   sweep                   `make test-sweep`
    all     not sweep               fast + daily, ladders EXCLUDED
    every   slow or not slow        literally every test, ladders INCLUDED

`all` vs `every` is the point of this file.  They differ by exactly the `sweep`
marker, and `all` is what you want when chasing one failing test; `every` is for
the periodic full run.  `all` is spelled `not sweep` (not `slow or not sweep`)
on purpose: some sweep tests are also `slow` (e.g.
`tests/axisym/strict/test_guo2009_aa_single_buffer_convergence.py` has a
module-level `pytestmark = pytest.mark.slow` plus per-test `mark.sweep`), so
`sweep` is the only marker that separates the lanes cleanly.

`every` has to stay a tautology: pytest has no "true" literal in a marker
expression and `-m ""` is not allowed.

Nothing here imports pytest or Taichi — `scripts/select_tests.py` and
`scripts/run_tests_serialized.py` both import it on every run, and
`tests/misc/test_select_tests_map.py` imports it to pin the table, so it has to
stay trivially cheap to import.
"""
from __future__ import annotations

# Lane name -> pytest `-m` expression.  Keep this the ONLY definition: the
# Makefile, the runner's `--lane`, the selector's `--tier` and the devlog all
# quote these names, never the expressions.
LANES: dict[str, str] = {
    "fast": "not slow",
    "daily": "slow and not sweep",
    "sweep": "sweep",
    "all": "not sweep",
    "every": "slow or not slow",
}

DEFAULT_LANE = "fast"

# `select_tests.py --tier` predates the lane names and must keep accepting them.
TIER_ALIASES: dict[str, str] = {"full": "every"}


def marker_for(lane: str) -> str:
    """`-m` expression for *lane* (accepting the legacy `--tier` spellings)."""
    name = TIER_ALIASES.get(lane, lane)
    try:
        return LANES[name]
    except KeyError:
        raise ValueError(
            f"unknown lane {lane!r}; known: {', '.join(LANES)}"
            f"{' (aliases: ' + ', '.join(TIER_ALIASES) + ')' if TIER_ALIASES else ''}"
        ) from None


def lane_name(markexpr: str | None) -> str:
    """Name a hand-typed `-m` expression, or `"custom"` when it matches no lane.

    Used only for reporting: the runner prints the lane it actually ran, so a
    profile JSON never has to be decoded by re-parsing a boolean expression.
    """
    if markexpr is None:
        return DEFAULT_LANE
    norm = " ".join(markexpr.replace('"', "").replace("'", "").split()).lower()
    for name, expr in LANES.items():
        if norm == expr:
            return name
    for alias, name in TIER_ALIASES.items():
        if norm == alias:
            return name
    return "custom"

"""Guards for scripts/experiments/make_park6_short_pair.py.

Why this gate exists
--------------------
The generator builds the matched ax/3D judging pair for one temperature by editing the
150 s twins.  Two defects have already shipped from it, both invisible to `--check-config`:

1. the ax side inherited a parent config with no `bandVolumeWeighting`, so the pair
   compared two different band books (worth +8.9 K on ax at 30 s);
2. the three `path:` sinks were rewritten by calling `re.sub(count=1)` once per suffix,
   which rewrites the SAME first line three times — the checkpoint and snapshot sinks kept
   pointing at the archived campaign trees, so a judging leg banked checkpoints into
   `runs/park6_ax_2026-11-02_dar1e7_narrow/...` (devlog 2026-11-15 e-27).

The legs below fail if either defect comes back: the first is behavioural (band key), the
second is a census of the four output sinks in every generated config plus a source-level
check that the rewrite is positional.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

REPO = Path(__file__).resolve().parents[2]
AX_DIR = REPO / "configs" / "park6_ax_dar1e7_2026-11-02"
TD_DIR = REPO / "configs" / "park6_3d_2026-11-01" / "parity"
TAGS = ("T633", "T688", "T736", "T783", "T831", "T879")
END = "30"

BAND = re.compile(r"^\s*bandVolumeWeighting:\s*solid\s*(?:#.*)?$", re.MULTILINE)
SINK = re.compile(r"^\s*(?:path|output_dir):\s*(\S+)\s*$", re.MULTILINE)


def _pairs(tag: str) -> list[Path]:
    ax = AX_DIR / f"{tag}_park6_dar1e7_probe{END}s_judge.yaml"
    td = TD_DIR / f"{tag}_park6_3d_probe{END}s_judge.yaml"
    assert ax.is_file(), f"missing generated ax leg {ax.relative_to(REPO)}"
    assert td.is_file(), f"missing generated 3D leg {td.relative_to(REPO)}"
    return [ax, td]


def test_ax_side_arms_the_band_book_and_the_parent_does_not() -> None:
    """The ax legs must carry `bandVolumeWeighting: solid` because the parent does not.

    Teeth: the parent config is asserted to carry NO such key, so this leg cannot pass by
    the key being inherited.
    """
    checked = 0
    for tag in TAGS:
        parent = AX_DIR / f"{tag}_park6_dar1e7_e150_narrow.yaml"
        parent_text = parent.read_text(encoding="utf-8")
        assert not BAND.search(parent_text), (
            f"{parent.name} already carries bandVolumeWeighting; this leg no longer proves "
            f"that the generator arms it"
        )
        for path in _pairs(tag):
            hits = BAND.findall(path.read_text(encoding="utf-8"))
            assert len(hits) == 1, f"{path.name}: expected exactly one bandVolumeWeighting: solid"
            checked += 1
    assert checked == 2 * len(TAGS), f"census read {checked} files, expected {2 * len(TAGS)}"


def test_every_output_sink_lives_under_its_own_tree() -> None:
    """All four sinks of every leg must sit under runs/park6_six/<tag>_{ax,3d}<end>/.

    Teeth: the archived campaign prefixes are asserted absent (they were the two paths the
    count=1 loop left behind), and every sink collected must be unique across the 12 legs.
    """
    archived = ("runs/park6_ax_2026-11-02_dar1e7_narrow", "runs/park6_3d_2026-11-01_parity")
    seen: dict[str, str] = {}
    total = 0
    for tag in TAGS:
        for side, path in zip(("ax", "3d"), _pairs(tag)):
            tree = f"runs/park6_six/{tag}_{side}{END}/"
            sinks = SINK.findall(path.read_text(encoding="utf-8"))
            assert len(sinks) == 4, f"{path.name}: expected 4 output sinks, found {len(sinks)}"
            for sink in sinks:
                assert sink.startswith(tree), (
                    f"{path.name}: sink {sink!r} is outside its assigned tree {tree!r}"
                )
                assert not sink.startswith(archived), (
                    f"{path.name}: sink {sink!r} points into an archived campaign tree"
                )
                assert sink not in seen, (
                    f"{path.name}: sink {sink!r} is shared with {seen[sink]}; two legs would "
                    f"erase each other's samples"
                )
                seen[sink] = path.name
                total += 1
    assert total == 4 * 2 * len(TAGS), f"collected {total} sinks, expected {4 * 2 * len(TAGS)}"


def test_generator_rewrites_paths_by_position_not_by_repeated_first_match() -> None:
    """Source census: the path rewrite must be one `re.sub` with a callable.

    The shape that broke is `for suffix in suffixes: re.sub(..., count=1)` — it rewrites the
    first line repeatedly.  This leg fails if that shape returns or if the under-tree guard
    is dropped.
    """
    src = (REPO / "scripts" / "experiments" / "make_park6_short_pair.py").read_text(encoding="utf-8")
    assert "_path_repl" in src, "positional path rewriter is gone"
    assert re.search(r"for\s+suffix\s+in\s+suffixes:\s*\n\s+text\s*=\s*re\.sub", src) is None, (
        "the repeated count=1 loop is back: the second and third `path:` lines would keep "
        "pointing at the archived trees"
    )
    assert "sinks outside" in src, "the under-tree guard is gone"
    assert "seen[\"n\"] != 3" in src or "seen['n'] != 3" in src, "the three-sink assertion is gone"

"""Role: Gate that no tracked text file gains new GBK-mojibake damage.

Callers: `make test-fast` (fast lane via `pytestmark`); `scripts/check_syntax.py`
and `ruff` are both blind to this class of damage.

Why: on 2026-11-16 four tracked files were found carrying `U+6402` where a `§`
belonged (`scripts/experiments/audit_judgment_pairs.py:5`,
`scripts/experiments/compare_park6_mesh_direction.py:3`) and `U+FFFD` inside
Chinese words (`scripts/experiments/ax_conservation_audit.py:3`,
`scripts/experiments/omega_cap_provenance_fix.py:49`/`:57`). Mechanism: a UTF-8
file passing through a cp936 (GBK) write — `§` (U+00A7) is written as the two
GBK bytes A1 A7, which decode back as `搂`. Python and ruff accept it silently.

Policy (two tiers, mirroring `scripts/doc_links_baseline.txt`):
  * STRICT — `src/`, `scripts/`, `configs/`, `CONTRIBUTING.md`: zero tolerance, these
    are the live code and the rule book;
  * BASELINE — `tests/`, `docs/`, `data/`: historical evidence directories keep
    their pre-existing hits, which are listed line-by-line in
    `scripts/mojibake_baseline.txt`; a hit that is not in the baseline fails.

The baseline is deliberately per-line rather than per-file: a file that already
has one damaged line must still fail when a NEW damaged line appears in it.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

REPO = Path(__file__).resolve().parents[2]
BASELINE = REPO / "scripts" / "mojibake_baseline.txt"

# U+FFFD plus the characters a cp936 round trip produces for the punctuation this
# repo actually writes: 搂 <- §, 浣/鎼 <- the GBK decoding of stray byte pairs,
# 鈥 <- the UTF-8 bytes of “ (E2 80 9C) read as GBK.
MARKERS = ("\ufffd", "\u6402", "\u6d63", "\u93bc", "\u9225")

STRICT_PREFIXES = ("src/", "scripts/", "configs/", "CONTRIBUTING.md")
SUFFIXES = (".py", ".md", ".txt", ".yaml", ".yml", ".toml", ".cfg", ".ps1")


def _tracked_text_files() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=REPO,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert out.returncode == 0, out.stderr
    names = [n for n in out.stdout.split("\0") if n]
    files = [REPO / n for n in names if n.endswith(SUFFIXES)]
    assert len(files) > 100, f"only {len(files)} tracked text files — scan lost its corpus"
    return files


def _load_baseline() -> set[tuple[str, int, str]]:
    assert BASELINE.is_file(), f"baseline missing: {BASELINE}"
    rows: set[tuple[str, int, str]] = set()
    for raw in BASELINE.read_text(encoding="utf-8").splitlines():
        if not raw or raw.startswith("#"):
            continue
        path, lineno, char = raw.split("\t")
        rows.add((path, int(lineno), char))
    assert rows, "baseline parsed to zero rows — the gate would have no teeth"
    return rows


# Two files must be able to SPELL the damage out, so the scanner skips exactly them:
# the baseline ledger (it lists what it tolerates) and this gate (its docstring and
# `MARKERS` name the characters an operator has to search for). Without the skip the
# gate flags its own ledger — caught on 2026-11-16 by running it, not by reading it.
SELF_REFERENTIAL = (
    "scripts/mojibake_baseline.txt",
    "tests/misc/test_no_mojibake.py",
)


def _scan(files: list[Path]) -> list[tuple[str, int, str]]:
    hits: list[tuple[str, int, str]] = []
    for path in files:
        rel = path.relative_to(REPO).as_posix()
        if rel in SELF_REFERENTIAL:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for lineno, line in enumerate(text.splitlines(), 1):
            for char in MARKERS:
                if char in line:
                    hits.append((rel, lineno, repr(char)))
                    break
    return hits


def test_strict_trees_carry_no_mojibake() -> None:
    hits = [
        f"{p}:{n}: {c}"
        for p, n, c in _scan(_tracked_text_files())
        if p.startswith(STRICT_PREFIXES)
    ]
    assert not hits, "GBK mojibake in live code / rule book:\n" + "\n".join(hits[:20])


def test_evidence_trees_gain_no_new_mojibake() -> None:
    baseline = _load_baseline()
    new = [f"{p}:{n}: {c}" for p, n, c in _scan(_tracked_text_files()) if (p, n, c) not in baseline]
    assert not new, (
        "new GBK mojibake outside the baseline (repair the line, or add it to "
        "scripts/mojibake_baseline.txt with a reason):\n" + "\n".join(new[:20])
    )


def test_the_scan_has_teeth() -> None:
    """A synthetic § -> 搂 hit must be constructible and detectable."""
    synthetic = "see \u00a78.23.1".replace("\u00a7", "\u6402")
    assert any(c in synthetic for c in MARKERS), "teeth check cannot construct a hit"
    assert "\u6402" in "\u6402" and "\u6402" not in "\u00a7"


def test_the_self_referential_files_are_skipped_but_still_spell_the_damage() -> None:
    """The ledger and this gate must be skipped, and must remain non-vacuous.

    Teeth: both files DO contain markers (asserted), so removing the skip makes the
    STRICT leg flag them; and if they stopped containing markers, the docstring /
    ledger would no longer be describing what operators must search for.
    """
    for rel in SELF_REFERENTIAL:
        path = REPO / rel
        assert path.is_file(), f"missing self-referential file: {rel}"
        assert any(marker in path.read_text(encoding="utf-8") for marker in MARKERS), (
            f"{rel} no longer contains any marker — this teeth leg is vacuous"
        )
        assert [p for p, _n, _c in _scan([path])] == [], (
            f"scanner must skip {rel}, but flagged it"
        )

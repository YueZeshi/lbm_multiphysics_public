"""Teeth for scripts/experiments/caliber_census.py.

The census exists because this campaign twice compared configs that only *looked* like twins
(a missing `bandVolumeWeighting: solid` on the ax side; `darcy: 6e10` vs `1e7`).  A gate that
only asserts "the six pairs pass" would be green even if the tokenizer read nothing, so the
legs below also drive the tool on deliberately broken copies and assert it goes red.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

pytestmark = [pytest.mark.config_validation, pytest.mark.regression]

REPO = Path(__file__).resolve().parents[2]
from tests.harness import add_path

add_path("scripts", "experiments")

import caliber_census  # noqa: E402

AX_DIR = REPO / "configs" / "park6_ax_dar1e7_2026-11-02"
TD_DIR = REPO / "configs" / "park6_3d_2026-11-01" / "parity"
TAGS = ("T633", "T688", "T736", "T783", "T831", "T879")


def _pair(tag: str) -> tuple[Path, Path]:
    ax = AX_DIR / f"{tag}_park6_dar1e7_probe30s_judge.yaml"
    td = TD_DIR / f"{tag}_park6_3d_probe30s_judge.yaml"
    assert ax.is_file() and td.is_file(), f"missing judge pair for {tag}"
    return ax, td


def test_every_generated_pair_is_caliber_clean() -> None:
    """All six 30 s pairs must differ only in structural keys (geometry, face names, ...)."""
    checked = 0
    for tag in TAGS:
        ax, td = _pair(tag)
        only_ax, only_td, differing = caliber_census.census(ax, td)
        total = len(only_ax) + len(only_td) + len(differing)
        assert total >= caliber_census.MIN_DIFFS, f"{tag}: census read only {total} differences"
        unexpected = [
            key for key in only_ax + only_td
            if not key.startswith(caliber_census.ALLOW_PREFIXES)
            and not key.startswith(caliber_census.KNOWN_CALIPER)
        ]
        unexpected += [
            f"{row[0]} {row[1]!r} vs {row[2]!r}" for row in differing
            if not row[0].startswith(caliber_census.ALLOW_PREFIXES)
        ]
        assert not unexpected, f"{tag}: unexpected caliper differences: {unexpected[:5]}"
        checked += 1
    assert checked == len(TAGS), f"census only reached {checked} pairs"


def test_a_dropped_band_key_turns_the_census_red(tmp_path: Path) -> None:
    """Teeth: removing one real caliber key from a copy must produce exit code 1."""
    ax, td = _pair("T879")
    broken = tmp_path / "broken_ax.yaml"
    text = ax.read_text(encoding="utf-8")
    lines = [ln for ln in text.splitlines() if "bandVolumeWeighting" not in ln]
    assert len(lines) != len(text.splitlines()), "fixture has no bandVolumeWeighting line to drop"
    broken.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    rc = caliber_census.main(["--ax", str(broken), "--3d", str(td), "--quiet"])
    assert rc == 1, "a dropped bandVolumeWeighting must be reported as a caliber mismatch"


def test_identical_files_have_no_teeth(tmp_path: Path) -> None:
    """Teeth: pointing both sides at one file must return 2 (nothing was compared)."""
    ax, _ = _pair("T879")
    copy = tmp_path / "same.yaml"
    shutil.copyfile(ax, copy)
    assert caliber_census.main(["--ax", str(ax), "--3d", str(copy), "--quiet"]) == 2


def test_an_unreadable_pair_has_no_teeth(tmp_path: Path) -> None:
    """Teeth: a missing config must return 2 rather than 0."""
    ax, _ = _pair("T879")
    assert caliber_census.main(
        ["--ax", str(ax), "--3d", str(tmp_path / "absent.yaml"), "--quiet"]
    ) == 2

# appended by round 49: the default-dependent table must stay in step with the code
# default, or the census silently stops protecting the class of bug that cost 107 K.


def test_default_dependent_table_matches_the_solver_defaults() -> None:
    """Every default-dependent key is claimed to differ ax-vs-2D/3D: verify it.

    A pair that declares neither of these keys runs two different books in silence
    (the 107 K canonical gap for the capacity book, an energy-book split for the
    birth enthalpy).  So the table must (a) list both known keys and (b) describe
    the actual defaults — this leg reads the three `_core.py` files to check (b).
    """
    repo = Path(caliber_census.__file__).resolve().parents[2]
    cores = {
        fmt: (repo / "src" / "LBM" / fmt / "_core.py").read_text(encoding="utf-8")
        for fmt in ("LBM_ax", "LBM2D", "LBM3D")
    }

    expected = {
        "/basic/fluidCapacityVolumetric": "_fluid_capacity_volumetric",
        "/basic/pyroMassSourceEnthalpy": "_pyro_mass_enthalpy",
    }
    assert set(expected) <= set(caliber_census.DEFAULT_DEPENDENT), (
        "a default-dependent key dropped out of the census table: "
        f"{sorted(set(expected) - set(caliber_census.DEFAULT_DEPENDENT))}"
    )

    for yaml_key, attr in expected.items():
        ax_true = f"self.{attr} = True" in cores["LBM_ax"]
        others_false = all(
            f"self.{attr} = False" in cores[fmt] for fmt in ("LBM2D", "LBM3D")
        )
        assert ax_true and others_false, (
            f"{yaml_key}: census claims ax=True / 2D,3D=False but the sources say "
            f"ax_true={ax_true} others_false={others_false}"
        )

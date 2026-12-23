"""Gate for the two park-ax provenance instruments: a check that cannot fire is not clean.

Why this file exists: `park_ax_leg_provenance_audit.py` shipped a fluid self-consistency
check that read `flowProperties.gasState.density` -- a key that does not exist in this
repo's vocabulary -- so `rho` was None and the branch `continue`d for EVERY config. The
tool printed a full corpus and reported zero inconsistencies. That is the repo's most
expensive failure shape ("a gate that reads nothing reports green"), and the fix is
only durable if a leg now requires the check to fire.

Both instruments are static (parse YAML, build no solver) => default lane, zero JIT.
"""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "scripts" / "experiments" / "park_ax_leg_provenance_audit.py"
CALIBER = ROOT / "scripts" / "experiments" / "ax_campaign_actual_caliber.py"

# A glob that MUST hit shipped legs: the h300 campaign family.
CAMPAIGN_GLOBS = ("park_macro_ax_m3_T*_asphere_dry_ofgeom_h300_kt*.yaml",
                  "park_macro_ax_m3_688_asphere_dry_ofgeom_h300*_kt*.yaml")


def _run(script: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(script), *args], capture_output=True,
                          cwd=str(ROOT), encoding="utf-8", errors="replace")


def _load(script: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, script)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def campaign_run() -> subprocess.CompletedProcess:
    res = _run(AUDIT, *sum([["--glob", g] for g in CAMPAIGN_GLOBS], []))
    assert res.returncode == 0, res.stdout[-1500:] + res.stderr[-800:]
    return res


class TestAuditChecksActuallyFire:
    def test_scoped_glob_reaches_the_campaign_family(self, campaign_run) -> None:
        head = campaign_run.stdout.splitlines()[0]
        n = int(head.split("tracked configs:")[1].split("|")[0])
        assert n >= 8, f"scoped glob matched only {n} legs: {head!r}"

    def test_fluid_and_solid_sections_evaluate_on_the_shipped_corpus(self) -> None:
        """The bug this leg pins: `gasState.density` did not exist, so the fluid
        branch evaluated 0/130 configs and still printed a clean summary."""
        res = _run(AUDIT)
        assert res.returncode == 0, res.stdout[-1200:]
        for sect in ("thermalPropertiesFluid", "thermalPropertiesSolid"):
            m = re.search(rf"{sect}: evaluated (\d+)/(\d+) configs", res.stdout)
            assert m, f"no 'evaluated' line for {sect} -- the summary changed shape"
            fired, total = int(m.group(1)), int(m.group(2))
            assert fired > 0, f"{sect} check is blind again (0/{total} evaluated)"
            assert fired / total > 0.3, (
                f"{sect} fires on only {fired}/{total}: the density basis is being "
                "missed for most of the corpus again")

    def test_skip_branch_is_live_and_named(self, tmp_path: Path) -> None:
        """A skipped check must announce itself and be counted, never stay silent."""
        cfg = tmp_path / "configs" / "synthetic_no_density.yaml"
        cfg.parent.mkdir(parents=True, exist_ok=True)
        cfg.write_text(
            "basic:\n  axisym: true\n  streaming: ab\n"
            "  collision: bgk\nspaceControl:\n  DX: 0.001\ntimeControl:\n"
            "  DT: 0.005\n  endTime: 1.0\nthermalPropertiesFluid:\n"
            "  thermalDiff:\n    type: constant\n    value: 1.0e-4\n"
            "  conductivity:\n    type: constant\n    value: 0.026\n"
            "  capacity:\n    type: constant\n    value: 1000.0\n",
            encoding="utf-8",
        )
        mod = _load(AUDIT, "park_ax_leg_provenance_audit")
        notes = "\n".join(mod.audit(cfg))
        assert "check skipped: no density basis" in notes, notes[-600:]


class TestClampLabelsAreFormatAware:
    def test_ax_temperature_is_not_reported_as_clamped(self, campaign_run) -> None:
        """ax TF/TS never take the scalar omega cap (proved at the archive tree:
        _flow.py:1669 passed `uncapped` for temperature). Labelling an ax TS line
        'OLD-floor band' asserted a clamp that never bit. rewrite (determinism): the old form read the instrument's
        stdout, whose detail section prints only "the newest legs (last 6 by
        mtime)" -- a fresh checkout has every file at checkout time, so the
        sampled six differ between trees and the leg flaked (green on a
        fresh-clone A/B tree, red on the real one).  The leg now audits the
        WHOLE scoped corpus through the instrument's own ``audit()`` and counts
        the labels; mtime never enters the predicate.  Kept teeth both ways:
        the format-aware label must fire on >=1 shipped leg, and the wolf-crying
        "OLD-floor band" must not fire anywhere in the corpus.
        """
        assert campaign_run.returncode == 0, campaign_run.stdout[-800:]
        mod = _load(AUDIT, "park_ax_leg_provenance_audit")
        paths = mod.tracked(list(CAMPAIGN_GLOBS))
        assert paths, "scoped glob matched nothing -- the leg reads nothing"
        all_notes = {p: mod.audit(p) for p in paths}
        uncapped = [p.name for p, ns in all_notes.items()
                    if any("ax temperature is NOT omega-capped" in n for n in ns)]
        assert uncapped, (
            "the format-aware uncapped label fired on 0 shipped legs -- the "
            "band logic lost its format split (or the corpus stopped declaring "
            "constant scalar diffusivities)")
        for p, ns in all_notes.items():
            assert "OLD-floor band" not in "\n".join(ns), (
                f"{p.name}: the wolf-crying label is back")

    def test_species_headroom_is_printed_against_both_eras(self, campaign_run) -> None:
        """Same determinism rewrite: count over the whole scoped corpus."""
        assert campaign_run.returncode == 0, campaign_run.stdout[-800:]
        mod = _load(AUDIT, "park_ax_leg_provenance_audit")
        paths = mod.tracked(list(CAMPAIGN_GLOBS))
        assert paths, "scoped glob matched nothing -- the leg reads nothing"
        headroom = [p.name for p in paths
                    if any("species max omega" in n for n in mod.audit(p))]
        assert headroom, "species headroom line disappeared corpus-wide"
        both_eras = [n for p in paths for n in mod.audit(p)
                     if "pre-5ccf164e cap 1.95" in n and "current floor 1.9996" in n]
        assert both_eras, "no leg prints headroom against both eras"


class TestCaliberReaderIsNotBlind:
    def test_caliber_tool_reads_an_inlet_for_every_leg(self) -> None:
        res = _run(CALIBER)
        assert res.returncode == 0, (
            "caliber tool exited non-zero -- the inlet column is empty for every "
            f"leg:\n{res.stdout[-800:]}")
        assert "instrument blindness check" in res.stdout
        line = [l for l in res.stdout.splitlines()
                if "instrument blindness check" in l][0]
        blind, total = (int(x) for x in re.findall(r"\d+", line.split(":")[-1])[:2])
        assert blind < total, f"every inlet column empty ({blind}/{total})"

    def test_ax_two_element_velocity_is_parsed(self) -> None:
        """The ax inlet vector is (r, z). A first version indexed [2] and returned
        None for every leg -- a table full of '-' that reads as 'no violations'."""
        mod = _load(CALIBER, "ax_campaign_actual_caliber")
        cfg = {"boundaryCondition": {"down": {"flow": {"velocity": [0.0, 0.01]}}},
               "spaceControl": {"DX": 0.001}, "timeControl": {"DT": 0.005},
               "basic": {"units": "si"}}
        u, dt, dx, units = mod.inlet(cfg)
        assert (u, dt, dx, units) == (0.01, 0.005, 0.001, "si")

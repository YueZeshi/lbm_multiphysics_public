"""Task-6 A/B legs: the three book switch arms on the 736 K epsfit baseline.

Mother: ``benchmarks/park3_ax/epsfit_/ax_T736_epsfit_e0.54.yaml``
(the six-temperature baseline: darcy 6e10, NASA-7, derived alpha, eps=0.54,
inlet 0.010).  Four legs, each a SINGLE-KNOB (or the named pair) change against
that mother -- name + the four output paths + the arm keys, nothing else:

===============  ==============================================================
..._p1_instant   thermalPropertiesSolid.diffusivityDensity: instantaneous  (P1)
..._p2_physical  thermalPropertiesFluid.capacityDensity: physical          (P2)
..._p1p2         both P1 and P2
..._pd_seepage   flowProperties.porousMomentumBook: seepage + the existing
                 porousEquilibriumSuperficial: true (the full seepage book, PD)
===============  ==============================================================

Text surgery (R50), never a YAML round-trip: every replacement asserts its hit
count, and the written leg is re-parsed and diffed against the mother to prove
the semantic diff is exactly the expected dotted-key set.  ``--check`` rebuilds
the expected text in memory and compares without writing (idempotence gate).

Usage::

    .venv\\Scripts\\python.exe scripts/experiments/ax_bookab_736_leg_maker.py
    .venv\\Scripts\\python.exe scripts/experiments/ax_bookab_736_leg_maker.py --check
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MOTHER = ROOT / "benchmarks/park3_ax/epsfit_2026-10-23/ax_T736_epsfit_e0.54.yaml"
OUT_DIR = ROOT / "benchmarks/park3_ax/bookab_736_2026-10-24"

OLD_NAME = "park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_ax_T736_epsfit_e0.54"
OLD_TOKEN = "ax_T736_epsfit_e0.54"
OLD_PATHS = (
    "runs/vtk_ax_T736_epsfit_e0.54",
    "runs/ckpt_ax_T736_epsfit_e0.54",
    "runs/snap_ax_T736_epsfit_e0.54.yaml",
    "runs/sampling_ax_T736_epsfit_e0.54",
)
PATH_KEYS = (
    "outputControl.vtk.path",
    "outputControl.checkpoint.path",
    "outputControl.snapshot.path",
    "sampling.output_dir",
)

_HEADER_DIFF = {"basic.name", *PATH_KEYS}

# (leg, [(section anchor, [key lines], dotted keys, {dotted key: expected value})])
LEGS = (
    (
        "p1_instant",
        (
            (
                "thermalPropertiesSolid:\n",
                [
                    "  # task-6 P1 arm (books.md §6.2): the DERIVED solid diffusivity",
                    "  # denominator uses the instantaneous rhos(t), the book the three",
                    "  # solid heat sources already divide by (default: frozen rhos_ref).",
                    "  diffusivityDensity: instantaneous",
                ],
                {"thermalPropertiesSolid.diffusivityDensity"},
                {"thermalPropertiesSolid.diffusivityDensity": "instantaneous"},
            ),
        ),
    ),
    (
        "p2_physical",
        (
            (
                "thermalPropertiesFluid:\n",
                [
                    "  # task-6 P2 arm (books.md §6.2): the gas heat capacity is built",
                    "  # from _rho_phys = rho_lattice*P0/(R*T), the gas mass the cell",
                    "  # actually holds (default: the lattice density).",
                    "  capacityDensity: physical",
                ],
                {"thermalPropertiesFluid.capacityDensity"},
                {"thermalPropertiesFluid.capacityDensity": "physical"},
            ),
        ),
    ),
    (
        "p1p2",
        (
            (
                "thermalPropertiesSolid:\n",
                [
                    "  # task-6 P1+P2 arms (books.md §6.2): solid conduction denominator",
                    "  # on the instantaneous rhos(t) ...",
                    "  diffusivityDensity: instantaneous",
                ],
                {"thermalPropertiesSolid.diffusivityDensity"},
                {"thermalPropertiesSolid.diffusivityDensity": "instantaneous"},
            ),
            (
                "thermalPropertiesFluid:\n",
                [
                    "  # ... and the gas capacity on _rho_phys (the gas mass actually",
                    "  # held); both legs of the P1/P2 batch share this file.",
                    "  capacityDensity: physical",
                ],
                {"thermalPropertiesFluid.capacityDensity"},
                {"thermalPropertiesFluid.capacityDensity": "physical"},
            ),
        ),
    ),
    (
        "pd_seepage",
        (
            (
                "flowProperties:\n",
                [
                    "  # task-6 PD arm (porous_book.md §7.1 candidate D, the full",
                    "  # superficial/seepage book): the porous momentum equation keeps",
                    "  # eps on the body drive and both drag coefficients (default),",
                    "  # AND its second-order equilibrium term drops the 1/eps",
                    "  # amplification (existing porousEquilibriumSuperficial switch).",
                    "  # The two keys answer different questions: this one is the",
                    "  # momentum book, the other the equilibrium's quadratic term.",
                    "  porousMomentumBook: seepage",
                    "  porousEquilibriumSuperficial: true",
                ],
                {
                    "flowProperties.porousMomentumBook",
                    "flowProperties.porousEquilibriumSuperficial",
                },
                {
                    "flowProperties.porousMomentumBook": "seepage",
                    "flowProperties.porousEquilibriumSuperficial": True,
                },
            ),
        ),
    ),
)


def _replace_once(text: str, old: str, new: str, what: str) -> str:
    hits = text.count(old)
    assert hits == 1, f"{what}: expected exactly 1 hit for {old!r}, got {hits}"
    return text.replace(old, new, 1)


def build_leg(leg: str, edits) -> str:
    """Return the expected leg text for ``leg`` (pure, used by --check too)."""
    text = MOTHER.read_text(encoding="utf-8")
    new_token = f"ax_T736_bookab_{leg}"
    new_name = OLD_NAME.replace(OLD_TOKEN, new_token)
    text = _replace_once(text, OLD_NAME, new_name, f"{leg}: basic.name")
    for old_path in OLD_PATHS:
        new_path = old_path.replace(OLD_TOKEN, new_token)
        text = _replace_once(text, old_path, new_path, f"{leg}: {old_path}")
    for anchor, key_lines, _keys, _values in edits:
        assert text.count(anchor) == 1, (
            f"{leg}: section anchor {anchor!r} not unique "
            f"({text.count(anchor)} hits)")
        block = anchor + "\n".join(key_lines) + "\n"
        text = text.replace(anchor, block, 1)
    return text


def _flatten(cfg, prefix="") -> dict:
    out = {}
    if isinstance(cfg, dict):
        for key, value in cfg.items():
            dotted = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                out.update(_flatten(value, dotted))
            else:
                out[dotted] = value
    return out


def _semantic_diff(leg: str, text: str, keys: set, values: dict) -> list[str]:
    """Re-parse and prove the diff against the mother is exactly ``keys``."""
    from ruamel.yaml import YAML

    yaml = YAML(typ="safe")
    mother = _flatten(yaml.load(MOTHER.read_text(encoding="utf-8")))
    leg_cfg = _flatten(yaml.load(text))
    problems = []
    diff = sorted(set(mother) ^ set(leg_cfg)
                  | {k for k in mother if k in leg_cfg and mother[k] != leg_cfg[k]})
    expected = set(_HEADER_DIFF) | set(keys)
    if set(diff) != expected:
        problems.append(
            f"{leg}: semantic diff is {diff}, expected {sorted(expected)}")
    for key, want in values.items():
        if leg_cfg.get(key) != want:
            problems.append(f"{leg}: {key} = {leg_cfg.get(key)!r}, want {want!r}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="compare only; write nothing")
    args = parser.parse_args()

    if not MOTHER.is_file():
        print(f"NO TEETH: mother config missing: {MOTHER}", file=sys.stderr)
        return 2

    failures = []
    for leg, edits in LEGS:
        dst = OUT_DIR / f"ax_T736_bookab_{leg}.yaml"
        # all keys requested by this leg, for the parse-level diff
        all_keys, all_values = set(), {}
        for _anchor, _lines, keys, values in edits:
            all_keys |= keys
            all_values.update(values)
        text = build_leg(leg, edits)
        failures.extend(_semantic_diff(leg, text, all_keys, all_values))

        if args.check:
            if not dst.is_file():
                failures.append(f"{leg}: MISSING {dst.relative_to(ROOT)}")
            elif dst.read_text(encoding="utf-8") != text:
                failures.append(f"{leg}: STALE {dst.relative_to(ROOT)}")
            else:
                print(f"OK      {dst.relative_to(ROOT)}")
        else:
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8", newline="\n")
            print(f"wrote   {dst.relative_to(ROOT)}")

    if failures:
        for problem in failures:
            print(f"FAIL {problem}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

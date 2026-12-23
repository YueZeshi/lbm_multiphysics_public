"""cb_judge's band-margin flag: a PASS at 0.2 K is not a PASS at 15 K.

Role: gate for scripts/experiments/cb_judge.py (audit 5.196.3). The acceptance bands for C-B1/C-B2
      are 20 K / 30 K while the spread between sampling conventions is measured at 2.0-4.4 K
      (audit 5.178.2 / 5.180), so a verdict that lands within that spread has to say so.
Callers: pytest (fast lane).
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "scripts" / "experiments" / "cb_judge.py"


def _load():
    # cb_judge imports its sibling ref_energy_like_for_like, so the script dir must be importable
    if str(SRC.parent) not in sys.path:
        sys.path.insert(0, str(SRC.parent))
    spec = importlib.util.spec_from_file_location("cb_judge_under_test", SRC)
    assert spec is not None and spec.loader is not None, "cannot load %s" % SRC
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _args(spread=2.0):
    # only the five thresholds judge_margins reads; keeps the gate independent of the CLI surface
    return argparse.Namespace(surface_k=20.0, centre_k=10.0, xmass_pp=3.0, early_k=30.0,
                              gradient_k=30.0, spread=spread)


def test_margin_of_a_thin_pass_is_reported():
    mod = _load()
    # GA-2 on runs/_ga2 (audit 5.196): d20 +22.55, d50 +29.80, centre -8.11, X +2.81 -> thin on three legs
    margins = dict(mod.judge_margins(4.92, -8.11, 2.81, 29.80, 3.19, _args()))
    assert abs(margins["C-B2 early"] - 0.20) < 1e-9, margins
    assert abs(margins["C-B1 X"] - 0.19) < 1e-9, margins
    assert abs(margins["C-B1 centre"] - 1.89) < 1e-9, margins
    thin = [(n, m) for n, m in margins.items() if 0.0 <= m < 2.0]
    assert {"C-B2 early", "C-B1 X", "C-B1 centre"} <= {n for n, _m in thin}, thin


def test_comfortable_margins_do_not_set_the_flag():
    mod = _load()
    margins = mod.judge_margins(4.92, -1.0, 0.5, 10.0, 3.19, _args())
    thin = [(n, m) for n, m in margins if 0.0 <= m < 2.0]
    assert thin == [], thin  # an always-on flag would be no flag at all


def test_out_of_band_margins_are_negative_not_thin():
    mod = _load()
    margins = dict(mod.judge_margins(4.92, -8.11, 2.81, 31.20, 3.19, _args()))
    assert margins["C-B2 early"] < 0.0, margins
    assert not (0.0 <= margins["C-B2 early"] < 2.0), margins


def test_shell_convention_matches_surface_history_bands():
    """The third surface convention must be the same band surface_history quotes (no divergence)."""
    mod = _load()
    src = (ROOT / "scripts" / "experiments" / "surface_history.py").read_text(encoding="utf-8")
    assert "BANDS = ((0.0, 1.5e-3), (5.25e-3, 7.25e-3), (11.7e-3, 12.5e-3))" in src, src[:400]
    text = SRC.read_text(encoding="utf-8")
    assert '"--shell-lo", type=float, default=11.7e-3' in text, "shell band lower edge drifted"
    assert '"--shell-hi", type=float, default=12.5e-3' in text, "shell band upper edge drifted"
    assert callable(mod.surface_shell)


def test_surface_history_header_promises_the_order_it_prints():
    """audit 5.197: the header listed Ts_c|Ts_mid|Ts_surf|Tg_c|... while the rows were Ts_c|Tg_c|..."""
    spec = importlib.util.spec_from_file_location(
        "surface_history_under_test", ROOT / "scripts" / "experiments" / "surface_history.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    cells = mod.header_cells()
    assert cells[:6] == ["Ts_c", "ref", "d", "Tg_c", "ref", "d"], cells
    assert cells[6:12] == ["Ts_mid", "ref", "d", "Tg_mid", "ref", "d"], cells
    assert cells[12:] == ["Ts_surf", "ref", "d", "Tg_surf", "ref", "d"], cells
    assert len(cells) == 18, cells
    # the rendered row must consume the same list: five fields per three bands, six values each
    src = (ROOT / "scripts" / "experiments" / "surface_history.py").read_text(encoding="utf-8")
    assert src.count("for tag, _s_name, _g_name, i_s, i_g in COLUMNS") == 1, "row order drifted"
    assert src.count("for _tag, s_name, g_name, _i_s, _i_g in COLUMNS") == 1, "header order drifted"


def test_flag_is_wired_to_the_cli_and_to_the_audit():
    src = SRC.read_text(encoding="utf-8")
    assert '"--spread"' in src, "the spread flag must stay a CLI option"
    assert "MARGINAL-PASS" in src, "the flag must print a name a reader can grep"
    audit = (ROOT / "docs" / "audit" / "lbm3d_pyrolysis_acceptance_2026-11-21.md").read_text(
        encoding="utf-8")
    assert "MARGINAL-PASS" in audit, "the audit must carry the same wording as the instrument"

"""Analyse the 879 K model-term probe legs (radiation power, probe profiles, A/B).

Role:
    Turn the probe legs' checkpoints into the quantities the model-term review
    asks for: the *running* band-radiation power and absorbed energy (the t=0
    static value is 16.0 W, not the 22 W the kernel comment claims), the
    centre/mid/surface solid temperatures at the OF probe radii, the burnt mass
    fraction, and the differences between the base leg, the raw-k leg and the
    born-enthalpy-off leg.
Callers:
    Invoked directly with the repository virtualenv Python after
    ``park3_model_term_probe_run.py`` finished:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_probe_analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROBE = ROOT / 'runs/park3_modelterm_probe_2026-10-28'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe_2026-10-28'
OF_DIR = ROOT / 'data/reference/park_macro_tga/879K/ofax'
LEGS = ('base', 'kraw', 'nobirth')

sys.path.insert(0, str(Path(__file__).resolve().parent))
from park3_model_term_probe_common import load_leg, of_reference  # noqa: E402


def main() -> int:
    legs = [load_leg(PROBE, leg, sample_dir=PROBE / leg) for leg in LEGS]
    result = {'legs': legs, 'of_reference': of_reference(OF_DIR)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'probe_analysis.json').write_text(
        json.dumps(result, indent=1, ensure_ascii=False), encoding='utf-8')
    for leg in legs:
        print(f"== {leg['leg']} ({leg['status']}, {leg.get('n_snapshots', 0)} snapshots)")
        for row in leg.get('rows', []):
            pr = row['probe_K']
            print(f"  t={row['t']:7.2f}s P_rad={row['power_rad_W']:7.3f}W "
                  f"E={row['cum_absorbed_J']:8.1f}J m/m0={row['mass_ratio']:.4f} "
                  f"T(0.5mm)={pr['centre']:.1f} T(6.25mm)={pr['mid']:.1f} "
                  f"T(12.2mm)={pr['surface']:.1f} Ts_max={row['ts_max_solid']:.1f}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

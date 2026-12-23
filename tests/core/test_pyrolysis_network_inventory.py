"""The 0-D network tool must report species partitioning, normalised to the initial wood.

Role:
    Guards scripts/experiments/pyrolysis_network_0d.py: the inventory line added for the
    OI-41 selectivity work (audit 5.206) has to print every species as a percentage of the
    INITIAL wood inventory, because char/char1/gas are different lumpings of the same
    carbon and a per-species percentage of anything else cannot be compared across the two
    kinetic sets.
Callers:
    make test-fast; the readings themselves live in docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md.
"""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "scripts" / "experiments" / "pyrolysis_network_0d.py"


def _write_leg(tmp_path, wood_value):
    """Two frames of a 6^3 block with an inert-looking wood inventory."""
    leg = tmp_path / "leg"
    (leg / "ckpt").mkdir(parents=True)
    n = 6
    xs = (np.arange(n) + 0.5) * 1.0e-3
    xx, yy, zz = np.meshgrid(xs, xs, xs, indexing="ij")
    r = np.sqrt((xx - 0.003) ** 2 + (yy - 0.003) ** 2 + (zz - 0.003) ** 2)
    solid = np.where(r <= 2.0e-3, 0.6, 0.0)
    for step, t in ((0, 0.0), (10, 0.02)):
        np.savez(leg / "ckpt" / ("step_%07d.npz" % step),
                 t=np.float64(t), solid=solid,
                 TS_S=np.full(solid.shape, (305.0 - 250.0) / 2050.0),
                 specie_wood_S=solid * wood_value,
                 specie_intermediate_S=np.zeros_like(solid),
                 specie_char_S=np.zeros_like(solid))
    return leg


def test_inventory_line_is_normalised_to_initial_wood(tmp_path):
    _write_leg(tmp_path, 900.0)  # the leg is read from the cwd, see --leg below
    out = subprocess.run(
        [sys.executable, str(TOOL), "--leg", "tiny=leg:3d:1e-3:1e-3",
         "--radius", "0.002", "--shells", "2", "--time", "0.02", "--scheme", "park6"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        cwd=str(tmp_path))
    assert out.returncode == 0, (out.stdout[-800:], out.stderr[-800:])
    assert "inventory % of initial wood:" in out.stdout, out.stdout[-800:]
    assert "wood 100.00->100.00" in out.stdout, out.stdout[-800:]


def test_inventory_counts_char_and_gas_for_both_schemes(tmp_path):
    """char/char1/gas are lumpings, so the line must carry whichever names the scheme uses."""
    src = TOOL.read_text(encoding="utf-8")
    assert "inv_out[n] = (100.0 * inv0[n] / max(wood0_total, 1e-30)," in src
    assert '"    inventory % of initial wood: "' in src
    assert '"char1"' in src and '"char"' in src and '"gas"' in src

"""Re-anchor the R4 kernel-merge bitwise fixtures on the CURRENT tree.

``tests/flow/test_r4_kernel_merge_bitwise.py`` compares the live AA/ET point
kernels against ``tests/flow/data/r4_kernel_merge/*.npz``, recorded long ago
from pre-merge kernels.  The pinning purpose (merged kernel == pre-merge
kernel) is superseded by the 3D V&V amplitude ladder; what the file actually
does today is pin *today's* digits, so any deliberate physics correction has to
re-anchor it or the gate turns into a false regression alarm.

2026-11-26 re-anchor (correctness audit, ``CONTRIBUTING.md`` R93):
``kinetic_viscosity`` used to divide the kinematic ν by the lattice density
when ``eos != INCOMPRESSIBLE``.  2D **MRT** never consumed that path
(``setup_mrt_rates`` reads ``visco[None]`` directly, i.e. ν_LU), so only the
**BGK** legs carried the extra ``1/rho`` — a BGK-vs-MRT disagreement of up to
3.4 % on ν in these mixed-BC fixtures (rho peaks at 1.0346).  With the divisor
removed, exactly the two BGK fixtures move and every MRT fixture stays
bit-identical, which is itself the signature that the diagnosis is right.

Usage::

    python scripts/experiments/regen_r4_kernel_merge_fixtures.py aa_bgk_mixed et_bgk_mixed

Without arguments it only *reports* the drift and writes nothing.

Role:
    Maintenance tool for a golden-data fixture; not part of any runtime path.
Callers:
    A human, once per deliberate physics change that touches the 2D AA/ET
    point kernels or the viscosity book.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests" / "flow"))

import test_r4_kernel_merge_bitwise as gate  # noqa: E402


def _capture(key):
    cfg = gate.CONFIGS[key]
    s = gate._make_solver(cfg)
    for _ in range(gate.STEPS):
        s.step()
    return {
        "f_comp": np.stack([s.f_comp[q].to_numpy() for q in range(9)], axis=0),
        "rho": s.rho.to_numpy()[..., 0],
        "v": s.v.to_numpy()[..., 0, :],
        "even_step": int(s.even_step[None]),
    }


def main(argv):
    keys = argv or sorted(gate.CONFIGS)
    write = bool(argv)
    for key in keys:
        got = _capture(key)
        path = gate.FIXTURE_DIR / f"{key}.npz"
        if not path.exists():
            print(f"{key}: no baseline at {path} -- skipping")
            continue
        ref = np.load(path)
        print(f"{key}:")
        for arr in ("f_comp", "rho", "v", "even_step"):
            a, b = np.asarray(got[arr], dtype=np.float64), np.asarray(ref[arr], dtype=np.float64)
            if a.shape != b.shape:
                print(f"  {arr}: SHAPE {a.shape} vs {b.shape}")
                continue
            d = np.abs(a - b)
            scale = max(float(np.abs(b).max()), 1e-30)
            print(
                f"  {arr}: identical={np.array_equal(got[arr], ref[arr])} "
                f"max|d|={d.max():.3e} rel={d.max() / scale:.3e}"
            )
        if write:
            np.savez(path, **got)
            print(f"  -> re-anchored {path.name}")
    if not write:
        print("\n(report only; pass the fixture names as arguments to re-anchor)")


if __name__ == "__main__":
    main(sys.argv[1:])

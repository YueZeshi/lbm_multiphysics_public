"""Stability and reasonableness sweep for the 2D species correction velocity.

Each case gets its own Taichi runtime (ti.init), so ti.static dispatch and the
compile-time correction flag are traced fresh -- cases cannot poison each
other through the kernel cache.

Reported per case:
  dev      max |sum(Y) - 1| after the run (mixture consistency)
  smin     minimum species mass fraction (positivity)
  mass     worst relative drift of any species' absolute mass sum(g)
  finite   all species fields finite

Recorded 2026-12-20 (200 steps, 3 species, D_A=D_B=1e-4):

  ratio 20, N=16   dev 2.578e-3 with the correction vs 7.565e-2 without
  ratio 100, N=16  dev 1.978e-1 vs 7.586e-2   (under-resolved: worse)
  ratio 100, N=64  dev 1.701e-2 vs 1.109e-1   (converged: 6.5x better)
  every case finite, worst species mass drift 3.1e-7

The rejected alternative (correction as an explicit linear source instead of a
velocity shift) gave ratio-100 dev 6.5 and a NaN blob, so the velocity shift is
the kept form.

Run:
    .venv/Scripts/python.exe scripts/experiments/2d_species_correction_stability_probe.py
"""
import os

import numpy as np
import taichi as ti

from LBM.util.flag import BC, BC_FLOW, STREAMING_MODEL

STEPS = 200
DX, DT = 1e-3, 1e-4


def run_case(n, form="concentration", diffs=(1e-4, 1e-4, 1e-4), speed=0.0,
             blob=False, streaming=None, force_correction=None):
    ti.init(arch=ti.cpu, cpu_max_num_threads=1, default_fp=ti.f64, log_level=ti.ERROR)
    from LBM.LBM2D import LBM2DSolver

    extra = {} if streaming is None else {"streaming_model": streaming}
    s = LBM2DSolver(
        X=n * DX, Y=n * DX, Z=DX, dx=DX, dt=DT,
        name="uc_stability", isThermal=False, isChemical=True, **extra,
    )
    s.set_BCs([BC_FLOW.periodic] * 4)
    names = ("A", "B", "N2")
    for name in names:
        s.add_species(name, fixed=False, molar_mass=1.0)
    s.set_inert_specie("N2")
    for name, d in zip(names, diffs):
        s.set_specie_diff(name, d)
    for name in names:
        for face in range(4):
            s.set_specie_BC(name, face, BC.periodic)
    s.set_species_diffusion_form(form)
    if force_correction is not None:
        s.species_correction_needed = lambda: bool(force_correction)
    s.init_simulation()
    s.rho.fill(1.0)
    s.v.fill(0)
    if speed:
        v = np.zeros((s.nx, s.ny, s.nz, 3), dtype=np.float32)
        v[..., 0] = speed
        s.v.from_numpy(v)
    s.init_kernel()

    shape = (s.nx, s.ny, s.nz)
    if blob:
        a = np.zeros(shape)
        a[n // 2 - 2:n // 2 + 2, n // 2 - 2:n // 2 + 2, :] = 0.8
        b = np.zeros(shape)
        n2 = 1.0 - a - b
    else:
        x = np.arange(n)[:, None, None] / n
        a = 0.4 + 0.1 * np.cos(2 * np.pi * x)
        b = 0.2 + 0.05 * np.sin(4 * np.pi * x)
        n2 = 1.0 - a - b
    for name, value in zip(names, (a, b, n2)):
        idx = s.specieName.index(name)
        s.species[idx].S.from_numpy(np.broadcast_to(value, shape).astype(np.float32))
    s.init_kernel()

    def fields():
        return [s.species[k].S.to_numpy() for k in range(len(names))]

    def masses():
        return [float(sum(f.to_numpy().sum() for f in s.species[k].g_comp))
                for k in range(len(names))]

    mass0 = masses()
    for _ in range(STEPS):
        s.step()
    snap = fields()
    mass1 = masses()
    total = sum(snap)
    dev = float(np.max(np.abs(total - 1.0)))
    smin = float(min(np.min(f) for f in snap))
    mass_drift = max(abs(m1 - m0) / max(abs(m0), 1e-30)
                     for m0, m1 in zip(mass0, mass1))
    finite = all(np.isfinite(f).all() for f in snap)
    return snap, (dev, smin, mass_drift, finite)


def report(tag, metrics):
    dev, smin, mass_drift, finite = metrics
    print(f"{tag:52s} dev={dev:.3e} smin={smin:+.3e} mass={mass_drift:.2e} finite={finite}")


CASES = [
    ("equal D, correction ON", dict(diffs=(1e-4, 1e-4, 1e-4), force_correction=True)),
    ("equal D, correction OFF", dict(diffs=(1e-4, 1e-4, 1e-4), force_correction=False)),
    ("ratio 1 (D=1e-4)", dict(diffs=(1e-4, 1e-4, 1e-4))),
    ("ratio 5 (D_N2=5e-4)", dict(diffs=(1e-4, 1e-4, 5e-4))),
    ("ratio 20 (D_N2=2e-3)", dict(diffs=(1e-4, 1e-4, 2e-3))),
    ("ratio 100 (D_N2=1e-2)", dict(diffs=(1e-4, 1e-4, 1e-2))),
    ("ratio 20, correction OFF", dict(diffs=(1e-4, 1e-4, 2e-3), force_correction=False)),
    ("ratio 100, correction OFF", dict(diffs=(1e-4, 1e-4, 1e-2), force_correction=False)),
    ("ratio 100 N=64, correction ON", dict(n=64, diffs=(1e-4, 1e-4, 1e-2))),
    ("ratio 100 N=64, correction OFF", dict(n=64, diffs=(1e-4, 1e-4, 1e-2),
                                           force_correction=False)),
    ("blob, ratio 5", dict(diffs=(1e-4, 1e-4, 5e-4), blob=True)),
    ("blob, ratio 100", dict(diffs=(1e-4, 1e-4, 1e-2), blob=True)),
    ("advection u=0.03, ratio 20", dict(diffs=(1e-4, 1e-4, 2e-3), speed=0.03)),
    ("mass_fraction, ratio 20", dict(form="mass_fraction", diffs=(1e-4, 1e-4, 2e-3))),
    ("concentration AA, ratio 20", dict(diffs=(1e-4, 1e-4, 2e-3),
                                       streaming=STREAMING_MODEL.AA)),
]

_only = os.environ.get("PROBE_ONLY")
if _only:
    CASES = [case for case in CASES if _only in case[0]]

snapshots = {}
for tag, kwargs in CASES:
    try:
        snap, metrics = run_case(kwargs.pop("n", 16), **kwargs)
        snapshots[tag] = snap
        report(tag, metrics)
    except Exception as exc:  # noqa: BLE001 - one bad case must not stop the sweep
        print(f"{tag:52s} RAISED {type(exc).__name__}: {str(exc)[:100]}")

a_on = snapshots.get("equal D, correction ON")
a_off = snapshots.get("equal D, correction OFF")
if a_on is not None and a_off is not None:
    print("\nequal D bitwise identical: "
          f"{all(np.array_equal(x, y) for x, y in zip(a_on, a_off))}")

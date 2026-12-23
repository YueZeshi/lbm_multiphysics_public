"""ax_sphere_conduction_ab.py - LBM vs independent FV, same sphere mask, no sources.

The radial oracle (ax_ts_radial_operator_oracle.py) measures a z-UNIFORM field,
so it cannot see the axial link.  The production residual is on a sphere whose
gradients are strongly axial near the poles, so this fixture keeps the axial
direction in play:

  * the production sphere mask (R = 12.7 mm, dx = 5e-4, cell-centred r);
  * solid = 1 inside, 0 outside -> TS is confined to the sphere;
  * NO chemistry, NO radiation, NO interphase exchange (TF is seeded equal to
    TS so the exchange drive is identically zero);
  * adiabatic outer boundary (zeroGradient on all four faces + TS bounce-back
    at the solid/void staircase);
  * one smooth initial field with BOTH radial and axial curvature.

Both integrations then run the same physical time.  Any divergence is the
transport operator, because nothing else is switched on.  The FV uses the same
staircase mask and the same axisymmetric admittances (2(i+1)/(2i+1),
2i/(2i+1) radially, 1 axially, void neighbour contributes nothing).

A scalar summary that does not need a decay fit: for a body with an adiabatic
surface the volume-weighted mean is invariant, and the profile spread
(centre - surface) decays at a rate proportional to alpha.  Report both.

Console output is ASCII-only (Windows console is GBK; see CONTRIBUTING.md).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import taichi as ti

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ax_ts_effective_diffusivity_probe import build  # noqa: E402

DX, DT = 5e-4, 1e-3
ALPHA = 2.168e-7
R_SPH = 0.0127


def sphere_mask(nr, nz, dx, z0, R):
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    rr, zz = np.meshgrid(r, z - z0, indexing="ij")
    return (np.sqrt(rr ** 2 + zz ** 2) < R)


def shell_mask(mask):
    out = np.zeros_like(mask)
    q = mask.astype(np.int8)
    out[1:, :] |= mask[1:, :] & (q[:-1, :] == 0)
    out[:-1, :] |= mask[:-1, :] & (q[1:, :] == 0)
    out[:, 1:] |= mask[:, 1:] & (q[:, :-1] == 0)
    out[:, :-1] |= mask[:, :-1] & (q[:, 1:] == 0)
    out[0, :] = False
    return out


def lap(T, mask, dx):
    nr, nz = mask.shape
    acc = np.zeros_like(T)
    den = 2.0 * np.arange(nr) + 1.0
    for i in range(nr):
        d = den[i]
        a = np.zeros(nz)
        if i + 1 < nr:
            a += (2.0 * (i + 1) / d) * (T[i + 1] - T[i]) * mask[i + 1]
        if i - 1 >= 0:
            a += (2.0 * i / d) * (T[i - 1] - T[i]) * mask[i - 1]
        a += (np.roll(T[i], -1) - T[i]) * np.roll(np.int8(mask[i]), -1)
        a += (np.roll(T[i], 1) - T[i]) * np.roll(np.int8(mask[i]), 1)
        acc[i] = a / dx ** 2
    return acc


def fv_run(T0, mask, dx, alpha, dt, nsteps):
    T = T0.copy()
    for _ in range(nsteps):
        T = T + alpha * dt * lap(T, mask, dx)
    return T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nr", type=int, default=41)
    ap.add_argument("--nz", type=int, default=80)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--arch", default="cpu")
    args = ap.parse_args()

    ti.init(arch=ti.gpu if args.arch == "gpu" else ti.cpu)
    nr_req, nz_req = args.nr, args.nz
    d_lu = ALPHA * DT / DX ** 2
    s, alpha = build(nr_req, nz_req, DX, DT, d_lu)
    nr, nz = s.nr, s.nz
    z0 = 0.5 * nz * DX
    mask = sphere_mask(nr, nz, DX, z0, R_SPH)
    shell = shell_mask(mask)
    jc = int(round(z0 / DX))
    print("grid %d x %d  dx=%g dt=%g  D_lu=%.4e  alpha=%.4e" % (
        nr, nz, DX, DT, d_lu, alpha))
    print("sphere: %d cells, %d skin cells, centre (0,%d), z0=%.4f" % (
        int(mask.sum()), int(shell.sum()), jc, z0))

    w = np.tile(((np.arange(nr) + 0.5) * DX)[:, None], (1, nz))
    r = (np.arange(nr) + 0.5) * DX
    z = (np.arange(nz) + 0.5) * DX - z0
    rr, zz = np.meshgrid(r, z, indexing="ij")
    s2 = (rr ** 2 + zz ** 2) / R_SPH ** 2
    T0 = np.where(mask, 400.0 + 300.0 * (1.0 - s2), 300.0).astype(np.float32)

    s.solid.from_numpy(mask.astype(np.float32))
    s.init_field(s.TS_S, 0.0)
    s.TS_S.from_numpy(((T0 - 300.0) / 1000.0).astype(np.float32))
    s.init_field(s.TF_S, 0.0)
    s.TF_S.from_numpy(((T0 - 300.0) / 1000.0).astype(np.float32))
    s.init_simulation()

    def readout(tag, T):
        mean = float((T[mask] * w[mask]).sum() / w[mask].sum())
        ctr = float(T[0, jc])
        surf = float(T[shell].mean())
        print("  %-4s centre=%.3f  skin_mean=%.3f  spread=%.3f  <T>=%.4f" % (
            tag, ctr, surf, ctr - surf, mean))
        return ctr, surf, mean

    print()
    print("t = 0")
    readout("LBM", T0.astype(np.float64))
    print("  equator i=0,4,8,12,16,20,24: " + " ".join(
        "%.1f" % T0[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))

    nsub = max(1, args.steps // 4)
    for blk in range(1, 5):
        for _ in range(nsub):
            s.step()
        T = 300.0 + 1000.0 * s.TS_S.to_numpy().astype(np.float64)
        print("t = %.1f s (%d steps)" % (blk * nsub * DT, blk * nsub))
        readout("LBM", T)
        F = fv_run(T0.astype(np.float64), mask, DX, alpha, DT, blk * nsub)
        readout("FV", F)
        print("    equator LBM: " + " ".join("%.1f" % T[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))
        print("    equator FV : " + " ".join("%.1f" % F[i, jc] for i in (0, 4, 8, 12, 16, 20, 24)))
        print("    axis  LBM  : " + " ".join("%.1f" % T[0, j] for j in range(jc - 24, jc + 25, 6)))
        print("    axis  FV   : " + " ".join("%.1f" % F[0, j] for j in range(jc - 24, jc + 25, 6)))


if __name__ == "__main__":
    main()

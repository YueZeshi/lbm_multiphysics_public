"""Species selectivity: who ends up with the pyrolysed wood, per format.

Role:
    Read one checkpoint frame from a 3D or ax leg and report every pyrolysis
    species as a MASS in kg -- split into the particle and everything outside
    it -- so a cross-format disagreement can be attributed to a reaction branch
    or to transport out of the bed rather than to a bulk temperature or a
    total-energy difference.
Callers:
    Manual audit runs (docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md
    5.133). Not imported by the solver and not part of any gate.

Units, and why they differ per format:
    3D non-FIX species store a mass fraction in S and the true kg/m3 in
    raw_S (LBM3D/_core.py sets use_raw_S), so the gas mass comes from raw_S.
    ax non-FIX species store S as a mass fraction and the kernel divides the
    dS by lam on the way in (LBM_ax/_chemical.py), so the absolute
    concentration is S * rho_phys with rho_phys = rho_lattice * lam and
    lam = P0 / (R * T). Solid (FIX) species are a density in both formats,
    and their raw_S stays zero, so raw_S must never override a FIX species.
"""

import argparse
import glob
import os

import numpy as np

R_UNIVERSAL = 8.314462618
T_REF = 250.0
T_SCALE = 2050.0
SOLID = ("wood", "intermediate", "char", "moisture")


def no_teeth(message):
    print("NO TEETH: " + message)
    raise SystemExit(2)


def latest_frame(leg):
    for cand in (os.path.join(leg, "ckpt"), leg):
        frames = sorted(p for p in glob.glob(os.path.join(cand, "step_*.npz"))
                        if not p.endswith(".tmp.npz"))
        if frames:
            return frames[-1]
    return None


def inside_mask(shape, fmt, dx, centre, radius):
    if fmt == "3d":
        nx, ny, nz = shape
        x = (np.arange(nx) + 0.5) * dx - centre[0]
        y = (np.arange(ny) + 0.5) * dx - centre[1]
        z = (np.arange(nz) + 0.5) * dx - centre[2]
        rr = (x[:, None, None] ** 2 + y[None, :, None] ** 2
              + z[None, None, :] ** 2)
    else:
        nr, nz = shape
        r = (np.arange(nr) + 0.5) * dx
        z = (np.arange(nz) + 0.5) * dx - centre[2]
        rr = r[:, None] ** 2 + z[None, :] ** 2
    return rr <= radius ** 2


def species_mass(path, fmt, dx, p0, r_gas, centre, radius):
    data = np.load(path, allow_pickle=False)
    rho = np.asarray(data["rho"], float)
    if fmt == "3d":
        vol = np.full(rho.shape, dx ** 3)
        lam = None
    else:
        nr, nz = rho.shape
        r = (np.arange(nr) + 0.5) * dx
        vol = (2.0 * np.pi * r * dx * dx)[:, None] * np.ones((1, nz))
        temp = T_REF + T_SCALE * np.asarray(data["TF_S"], float)
        lam = p0 / (r_gas * np.maximum(temp, 1e-3))
    inside = inside_mask(rho.shape, fmt, dx, centre, radius)
    out = {}
    for key in data.files:
        if not key.startswith("specie_") or not key.endswith("_S"):
            continue
        name = key[len("specie_"):-2]
        if name.endswith("_raw"):
            continue
        field = np.asarray(data[key], float)
        if fmt == "ax" and name not in SOLID:
            field = field * rho * lam
        mass = field * vol
        out[name] = (float(mass.sum()), float(mass[inside].sum()))
    for key in data.files:
        if not key.startswith("specie_") or not key.endswith("_raw_S"):
            continue
        name = key[len("specie_"):-len("_raw_S")]
        if name in SOLID:
            continue
        mass = np.asarray(data[key], float) * vol
        out[name] = (float(mass.sum()), float(mass[inside].sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description="species masses in kg, per leg")
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR:3d|ax:DX")
    ap.add_argument("--p0", type=float, default=100000.0)
    ap.add_argument("--molemass-inert", type=float, default=0.0280134)
    ap.add_argument("--centre", default="0.0265,0.0265,0.150")
    ap.add_argument("--radius", type=float, default=0.0127)
    args = ap.parse_args()
    centre = tuple(float(v) for v in args.centre.split(","))
    if len(centre) == 2:
        centre = (centre[0], centre[0], centre[1])
    if len(centre) != 3:
        no_teeth("bad --centre, want X,Y,Z")
    legs = []
    for spec in args.leg:
        label, rest = spec.split("=", 1)
        parts = rest.rsplit(":", 2)
        if len(parts) != 3 or parts[1] not in ("3d", "ax"):
            no_teeth(f"bad --leg {spec!r}, want LABEL=DIR:3d|ax:DX")
        legs.append((label, parts[0], parts[1], float(parts[2])))
    r_gas = R_UNIVERSAL / args.molemass_inert
    tables = {}
    for label, path, fmt, dx in legs:
        frame = latest_frame(path)
        if frame is None:
            no_teeth("no frames under " + path)
        tables[label] = species_mass(frame, fmt, dx, args.p0, r_gas,
                                     centre, args.radius)
        print(f"leg {label:<10} {frame}")
    labels = [label for label, _, _, _ in legs]
    names = sorted({k for m in tables.values() for k in m})
    head0 = "species"
    head1 = "total [kg]"
    head2 = "in [kg]"
    head3 = "out [kg]"
    for lab in labels:
        print()
        print(f"--- {lab}   (in = inside r <= {args.radius * 1e3:g} mm)")
        print(f"{head0:<14}{head1:>16}{head2:>16}{head3:>16}")
        for name in names:
            tot, ins = tables[lab].get(name, (0.0, 0.0))
            print(f"{name:<14}{tot:>16.6e}{ins:>16.6e}{tot - ins:>16.6e}")
    if len(labels) >= 2:
        base = labels[0]
        for column, index in (("total", 0), ("in", 1)):
            print()
            head = "".join(f"{lab + chr(47) + base:>16}" for lab in labels[1:])
            print(f"ratio {column:<8}{head}")
            for name in names:
                a = tables[base].get(name, (0.0, 0.0))[index]
                cells = []
                for lab in labels[1:]:
                    b = tables[lab].get(name, (0.0, 0.0))[index]
                    cells.append(f"{b / a:>16.4f}" if a > 0 else f"{0:>16}")
                print(f"{name:<14}" + "".join(cells))


if __name__ == "__main__":
    main()

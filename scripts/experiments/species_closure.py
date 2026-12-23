"""Species bookkeeping closure probe (per-step dS stoich residual).

Role:    For one or more checkpoint legs, read the last frame and report the per-cell
         stoichiometric closure of the reaction source vector: for a mass-based 1:1
         network (``A => B``) the species entries of ``dS`` must sum to zero in every
         reacting cell. Prints the residual normalised by the largest per-cell |dS| so
         the number is comparable across grids and formats, plus the unit convention
         the sum is only meaningful under.
Callers: acceptance audit (docs/audit/lbm3d_pyrolysis_acceptance_2026-11-21.md),
         docs/design/acceptance_rescoping_2026-11-23.md. Manual tool, no test imports.

Unit conventions (read from the code, see audit 5.131):
  3D   ``specie_<sp>_dS`` is kg/m^3 per macro step for BOTH phases: FIX species
       (wood/intermediate/char) are densities and ``use_raw_S`` makes the non-FIX
       book absolute as well, so the raw sum is a mass residual.
  ax   ``src/LBM/LBM_ax/_chemical.py`` writes FIX entries as kg/m^3 but divides the
       non-FIX entries by ``lam = rho_phys / rho_lattice`` so the stored value stays a
       mass-fraction increment. The raw sum therefore mixes units; ``--ax-rho``
       multiplies the non-FIX block by the lattice density (the same convention the
       sampler uses for ``*_S_global_integral``, src/LBM/sampling.py:403-441).
"""

from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

FIX_SPECIES = ("wood", "intermediate", "char", "moisture")


def no_teeth(message: str) -> None:
    print(f"NO TEETH: {message}")
    raise SystemExit(2)


def latest_frame(leg: str):
    frames = sorted(glob.glob(os.path.join(leg, "step_*.npz")))
    frames = [f for f in frames if not f.endswith(".tmp.npz")]
    if not frames:
        no_teeth(f"no step_*.npz under {leg}")
    return frames[-1], np.load(frames[-1], allow_pickle=True)


def species_dS(z):
    out = {}
    for key in z.files:
        if key.startswith("specie_") and key.endswith("_dS"):
            name = key[len("specie_"):-len("_dS")]
            arr = np.asarray(z[key], float)
            if arr.size:
                out[name] = arr
    return out


def closure(tag: str, d, rho) -> None:
    fix = [n for n in d if n in FIX_SPECIES]
    non = [n for n in d if n not in FIX_SPECIES]
    active = max(d, key=lambda n: np.abs(d[n]).max())
    react = np.abs(d[active]) > 0.0
    if not react.any():
        print(f"{tag}: no reacting cells (max|dS|=0) -- inactive leg")
        return
    raw = np.zeros_like(d[active])
    for n in d:
        raw = raw + d[n]
    weighted = raw
    if rho is not None:
        weighted = np.zeros_like(raw)
        for n in fix:
            weighted = weighted + d[n]
        for n in non:
            weighted = weighted + d[n] * rho
    scale = float(np.abs(d[active]).max())
    n_react = int(react.sum())
    r_raw = float(raw[react].sum()) / (n_react * scale)
    r_w = float(weighted[react].sum()) / (n_react * scale)
    neg = int((weighted[react] < 0).sum())
    pos = int((weighted[react] > 0).sum())
    print(
        f"{tag}: cells={n_react} scale|dS|max={scale:.3e} "
        f"mean(raw)/scale={r_raw:+.4f} mean(weighted)/scale={r_w:+.4f} "
        f"weighted<0:{neg} >0:{pos}"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leg", action="append", required=True,
                    metavar="LABEL=DIR:FMT",
                    help="repeatable; FMT is 3d or ax")
    args = ap.parse_args()
    for spec in args.leg:
        if "=" not in spec or ":" not in spec:
            no_teeth(f"--leg wants LABEL=DIR:FMT, got {spec!r}")
        label, rest = spec.split("=", 1)
        leg, fmt = rest.rsplit(":", 1)
        if fmt not in ("3d", "ax"):
            no_teeth(f"unknown format {fmt!r} in {spec!r}")
        path, z = latest_frame(leg)
        d = species_dS(z)
        if not d:
            no_teeth(f"no specie_*_dS keys in {path}")
        rho = None
        if fmt == "ax" and "rho" in z.files:
            rho = np.asarray(z["rho"], float)
        closure(f"{label} [{fmt}] {os.path.basename(path)}", d, rho)
    return 0


if __name__ == "__main__":
    sys.exit(main())

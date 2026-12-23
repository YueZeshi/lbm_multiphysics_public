"""Per-cell reconciliation of the 879 K park3 ax legs against OpenFOAM.

Why this file exists
--------------------
Integral metrics (T_mw, X(t)) hide *where* the two codes disagree.  The overlay left exactly one unresolved question:

    at t = 100 s our packed legs run surface 865 K / interior 524 K, while
    OpenFOAM runs 917 K / 479 K.  Same alpha, same radiation law -- yet
    OpenFOAM's T_mw is 47 K *below* a grid-converged 1-D pure-conduction
    reference while ours sits on it.

So this script parses OpenFOAM's polyMesh (4180 cells, wedge +-1.5 deg) and
puts the two codes on the same r axis, cell by cell:

  * Ts(r), Y_wood(r) and the solid mass carried by each radial shell
  * OpenFOAM's solid-equation channels, volume integrated [W]:
        radiationSh, heatTransfer, heatUpGas, solidChemistrySh

Ground truth is `porosityF < 0.99` (332 stamped cells), not a radius test:
`sphereToCell` stamps fewer cells than a centre-inside test returns (353).

Usage
-----
    python scripts/experiments/park3_879k_of_profile.py --t 100
    python scripts/experiments/park3_879k_of_profile.py --t 20 100 --legs ofp ofp_sc
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OF_CASE = Path("//wsl$/Ubuntu2204/home/yzs/dev/benchmarks/of8/macroTGA_879K-ax")
CACHE = ROOT / "_tmp" / "of_mesh_cache.npz"
R_SPHERE = 12.7e-3
WEDGE = np.deg2rad(3.0)


# --------------------------------------------------------------------------
# OpenFOAM geometry
# --------------------------------------------------------------------------
def _read_list(path: Path) -> str:
    txt = path.read_text(errors="ignore")
    s = txt.index("\n(\n") + 3
    return txt[s : txt.rindex(")")]


def _ints(path: Path) -> np.ndarray:
    body = _read_list(path).replace("(", " ").replace(")", " ")
    return np.array([int(x) for x in body.split()])


def of_mesh():
    """Cell centres (r, z) and wedge volumes, straight out of polyMesh."""
    if CACHE.exists():
        d = np.load(CACHE)
        return d["r"], d["z"], d["vol"]
    mesh = OF_CASE / "constant" / "polyMesh"
    txt = (mesh / "points").read_text(errors="ignore")
    s = txt.index("\n(\n") + 3
    pts = np.array(
        [tuple(float(v) for v in ln.strip().strip("()").split())
         for ln in txt[s : txt.rindex(")")].splitlines() if ln.strip()]
    )
    faces = _read_list(mesh / "faces").splitlines()
    faces = [ln.strip() for ln in faces if ln.strip()]
    flist = []
    for ln in faces:
        a = ln.index("(")
        flist.append(np.array([int(x) for x in ln[a + 1 : ln.index(")")].split()]))
    own = _ints(mesh / "owner")
    nei = _ints(mesh / "neighbour")
    nC = int(own.max()) + 1
    nInt = len(nei)

    cellpts: list[list[int]] = [[] for _ in range(nC)]
    for n in range(nInt):
        o, nb_, f = int(own[n]), int(nei[n]), flist[n].tolist()
        cellpts[o].extend(f)
        cellpts[nb_].extend(f)
    for n in range(nInt, len(flist)):
        cellpts[int(own[n])].extend(flist[n].tolist())

    cen = np.zeros((nC, 3))
    vol = np.zeros(nC)
    for c, pl in enumerate(cellpts):
        idx = np.unique(np.array(pl))
        p = pts[idx]
        cen[c] = p.mean(axis=0)
        # wedge volume = theta * r_c * (r,z)-plane area; shoelace on convex hull
        rz = np.c_[np.hypot(p[:, 0], p[:, 1]), p[:, 2]]
        h = rz[_hull(rz)]
        x, y = h[:, 0], h[:, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        vol[c] = WEDGE * cen[c, 0] * area
    r = np.hypot(cen[:, 0], cen[:, 1])
    z = cen[:, 2]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(CACHE, r=r, z=z, vol=vol)
    return r, z, vol


def _hull(p: np.ndarray) -> np.ndarray:
    """Indices of the 2-D convex hull (monotone chain; no scipy dependency)."""
    pts = sorted(set(map(tuple, np.round(p, 12))))
    if len(pts) < 3:
        return np.arange(len(p))

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for q in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], q) <= 0:
            lower.pop()
        lower.append(q)
    for q in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], q) <= 0:
            upper.pop()
        upper.append(q)
    hull = lower[:-1] + upper[:-1]
    lookup = {q: n for n, q in enumerate(pts)}
    out = [lookup[q] for q in hull]
    # map back to the original rows
    rows = {}
    for n, q in enumerate(map(tuple, np.round(p, 12))):
        rows.setdefault(q, n)
    return np.array([rows[pts[k]] for k in out])


# --------------------------------------------------------------------------
# fields
# --------------------------------------------------------------------------
def read_of_scalar(t: int, name: str) -> np.ndarray | None:
    p = OF_CASE / str(t) / name
    if not p.exists():
        return None
    lines = p.read_text(errors="ignore").splitlines()
    for n, ln in enumerate(lines):
        if "nonuniform List<scalar>" in ln:
            cnt = int(lines[n + 1].strip())
            vals = []
            for ln2 in lines[n + 2 :]:
                s = ln2.strip()
                if s == ")":
                    break
                if s in ("(", ";", ""):
                    continue
                vals.append(float(s))
                if len(vals) == cnt:
                    break
            return np.array(vals)
    for ln in lines:
        if ln.strip().startswith("internalField") and "uniform" in ln:
            return np.full(4180, float(ln.split("uniform")[1].strip().rstrip(";")))
    return None


def read_lbm(ckpt: Path, t: float, dt: float):
    step = int(round(t / dt))
    p = ckpt / f"step_{step:07d}.npz"
    if not p.exists():
        best = min(ckpt.glob("step_*.npz"),
                   key=lambda q: abs(int(q.stem.split("_")[1]) - step))
        p = best
    d = np.load(p)
    span = 2300.0 - 250.0
    g = lambda k: 250.0 + np.asarray(d[k], np.float64) * span
    return dict(t=float(d["t"]), T=g("TS_S"), Tg=g("TF_S"),
                rhos=np.asarray(d["rhos"], np.float64),
                wood=np.asarray(d["specie_wood_S"], np.float64),
                inter=np.asarray(d["specie_intermediate_S"], np.float64),
                char=np.asarray(d["specie_char_S"], np.float64),
                file=p.name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, nargs="+", default=[100.0])
    ap.add_argument("--legs", nargs="+", default=["ofp"])
    ap.add_argument("--dx", type=float, default=1.0e-3)
    ap.add_argument("--dt", type=float, default=2.5e-3)
    ap.add_argument("--runs", default=str(ROOT / "runs"))
    ap.add_argument("--channels", action="store_true",
                    help="also integrate OpenFOAM's four solid channels")
    args = ap.parse_args()

    r_of, z_of, vol = of_mesh()
    print(f"polyMesh: {len(r_of)} cells, sum(V)={vol.sum()*1e6:.1f} cm^3")

    nb = 26
    edges = np.linspace(0.0, R_SPHERE + 0.6e-3, nb + 1)
    rc = 0.5 * (edges[1:] + edges[:-1])

    for t in args.t:
        tt = int(round(t))
        poro = read_of_scalar(tt, "porosityF")
        if poro is None:
            print(f"\nt={t:g}: no field dump at {OF_CASE/str(tt)}")
            continue
        rhos = read_of_scalar(tt, "rhos")
        Ts = read_of_scalar(tt, "Ts")
        Yw = read_of_scalar(tt, "Ywood")
        solid = poro < 0.99
        ms = rhos * (1.0 - poro) * vol
        print(f"\n=== t = {t:g} s   stamped cells = {solid.sum()}"
              f"   m_solid = {ms[solid].sum()*1e3:.4f} g"
              f"   (m0 = 5.3414 g) ===")

        if args.channels:
            print("  OF solid-equation channels, volume integrated [W]:")
            for nm in ("radiationSh", "heatTransfer", "heatUpGas",
                       "solidChemistrySh"):
                f = read_of_scalar(tt, nm)
                if f is None:
                    print(f"    {nm:<18} (absent)")
                    continue
                print(f"    {nm:<18} all={float((f*vol).sum()):+10.3f}"
                      f"  sphere={float((f*vol)[solid].sum()):+10.3f}"
                      f"  peak={float(f[solid].min()):+.3g}..{float(f[solid].max()):+.3g}")

        def binned(w, y, mask, rs):
            num = np.histogram(rs[mask], edges, weights=(w * y)[mask])[0]
            den = np.histogram(rs[mask], edges, weights=w[mask])[0]
            return np.where(den > 0, num / np.maximum(den, 1e-30), np.nan), den

        rs_of = np.hypot(r_of, z_of)
        T_of, m_of = binned(ms, Ts, solid, rs_of)
        Yw_of, _ = binned(ms, Yw, solid, rs_of)

        profs = {}
        yw_profs = {}
        for leg in args.legs:
            ck = Path(args.runs) / f"ckpt_ax_T879_{leg}"
            if not ck.exists():
                print(f"  [skip] {ck} missing")
                continue
            d = read_lbm(ck, t, args.dt)
            Ts_l = d["T"]
            nr, nz = Ts_l.shape
            dx = args.dx
            jc = int(round(0.150 / dx))
            band = int(round(0.008 / dx))
            j0, j1 = max(jc - band, 0), min(jc + band, nz)
            rl = (np.arange(nr) + 0.5) * dx
            zl = (np.arange(j0, j1) + 0.5) * dx - 0.150
            R2 = np.hypot(rl[:, None], zl[None, :])
            w = d["rhos"][:, j0:j1] * (2 * np.pi * rl * dx * dx)[:, None]
            msk = (d["rhos"][:, j0:j1] > 1.0) & (R2 < R_SPHERE)
            # normalise away the equatorial-band under-sampling: use per-shell
            num = np.histogram(R2[msk], edges, weights=(w * Ts_l[:, j0:j1])[msk])[0]
            den = np.histogram(R2[msk], edges, weights=w[msk])[0]
            profs[leg] = np.where(den > 0, num / np.maximum(den, 1e-30), np.nan)
            nw = np.histogram(
                R2[msk], edges,
                weights=(w * d["wood"][:, j0:j1]
                         / np.maximum(d["rhos"][:, j0:j1], 1e-9))[msk])[0]
            yw_profs[leg] = np.where(den > 0, nw / np.maximum(den, 1e-30), np.nan)
            print(f"  [{leg}] {d['file']} t={d['t']:.2f}  "
                  f"T_mw(band)={float((w*Ts_l[:,j0:j1])[msk].sum()/w[msk].sum()):.1f} K")

        hdr = f"{'r[mm]':>6} {'OF Ts':>7} {'OF Yw':>6}"
        for leg in profs:
            hdr += f" {leg+' Ts':>12}"
        for leg in profs:
            hdr += f" {leg+' Yw':>9}"
        print("  " + hdr)
        for k in range(nb):
            if not np.isfinite(T_of[k]):
                continue
            row = f"{rc[k]*1e3:6.2f} {T_of[k]:7.1f} {Yw_of[k]:6.3f}"
            for leg in profs:
                v = profs[leg][k]
                row += f" {v:12.1f}" if np.isfinite(v) else f" {'-':>12}"
            for leg in yw_profs:
                v = yw_profs[leg][k]
                row += f" {v:9.3f}" if np.isfinite(v) else f" {'-':>9}"
            print("  " + row)
        print("  OF solid mass per shell [%]:",
              " ".join(f"{100*x:.1f}" for x in m_of / m_of.sum()))


if __name__ == "__main__":
    main()

"""ax_omega_fleet_census.py -- every ax BGK config's D2Q5 relaxation rates,
placed against the MEASURED accuracy edge.

Motivation
----------
``measure_scalar_omega_bound.py`` (commit 9207d0e3) put the D2Q5 accuracy edge at

    omega*  in  (1.99013, 1.99703)

(gate 0.06, L = 24, Fo in [0.03, 0.15]; the 688 K production diffusivity passes
with 0.1 % margin, the 879 K one fails).  One production case was then found
sitting 0.317 % below that edge -- the Park 879 K leg, whose SOLID temperature
runs omega = 1.983812 while temperature fields are never omega-capped
(``_step_sources.py:219`` passes ``ti.static(not is_specie)`` POSITIONALLY).

One case is an anecdote.  This turns it into a fleet reading: which ax BGK
configs run closest to the edge, and does any run OUTSIDE it.

The docstring used to quote a config count here ("which of the 175 ax BGK
configs").  That number was already wrong when it was written, and it cannot be
right twice: the fleet grows and shrinks with `configs/`.  Run the tool for the
count; do not quote one from prose.  (reading: 162 BGK + 1 MRT configs
carry a derivable scalar diffusivity, 794 fields placed, 3 outside.)

TWO TIERS, and the difference is not cosmetic
---------------------------------------------
* **DERIVED** (the fleet table): read from config text --
  ``D_lu = D * DT / DX**2`` and ``omega = 1/(3*D_lu + 0.5)``.  Cheap, covers
  every config, but it is a re-derivation and a re-derivation can drift from
  the run (that is why ``ax_relaxation_rate_probe.py`` reads the solver's own
  rate arrays instead).
* **MEASURED** (the spot-check): ``--verify N`` builds the N configs nearest the
  edge through ``SimulationRunner._load_all`` and prints the solver's baked
  arrays.  Only a MEASURED reading may be quoted as "what the case runs".

The fleet table is printed as DERIVED until a spot-check row confirms it, and
the script says so.  Run the spot-check before quoting the fleet numbers.

Usage
-----
    python scripts/experiments/ax_omega_fleet_census.py
    python scripts/experiments/ax_omega_fleet_census.py --verify 5

Exit: 2 if no ax config was scanned (vacuous), 1 if the spot-check disagrees
with the derived table by more than 1e-4 (the derived tier is not licensed).
ASCII output only (Windows console is GBK).
"""
from __future__ import annotations

import argparse
import glob
import os

import yaml

EDGE_LO, EDGE_HI = 1.99013, 1.99703
UNRESOLVED = None

AX_DIRS = ("configs", "configs/studies")


def lattice_scale(cfg: dict) -> tuple[float, float] | None:
    tc = cfg.get("timeControl") or {}
    dt = tc.get("DT") or tc.get("dt")
    sc = cfg.get("spaceControl") or {}
    dx = sc.get("DX")
    if not dt or not dx:
        return None
    return float(dt), float(dx)


def omega_of(diffusivity: float, dt: float, dx: float) -> float:
    # BUG THIS FUNCTION ONCE GOT WRONG, and it looked like a physics finding:
    # written as `diffusivity * dt / dx * dx` -- left-associative, so the two dx
    # factors CANCEL and the lattice conversion collapses to `D*dt`.  That made
    # every fluid-temperature field read omega ~ 1.999999 (D_lu ~ 1e-7), i.e.
    # "30+ configs run outside the measured accuracy edge", which was purely the
    # instrument.  The solver reads 0.588235 for the same case.
    # Always parenthesise the square.  A derived tier with no spot-check is a
    # liability; that is why --verify exists.
    d_lu = diffusivity * dt / (dx * dx)
    return 1.0 / (3.0 * d_lu + 0.5)


def _constant(d: dict) -> float | None:
    if isinstance(d, dict) and d.get("type") == "constant":
        try:
            return float(d["value"])
        except (KeyError, TypeError, ValueError):
            return None
    return None


def _derived_alpha(cfg: dict, section: str) -> float | None:
    """alpha = k / (rho * cp) when the config declares constant k and cp.

    Returns None when the chain is not closed from text alone; those configs go
    to the MEASURED tier instead of being guessed.
    """
    sec = cfg.get(section) or {}
    td = sec.get("thermalDiff") or {}
    if td.get("type") != "derived":
        return None
    k = _constant(sec.get("conductivity") or {})
    cp = _constant(sec.get("capacity") or {})
    if k is None or cp is None:
        return None
    rho = None
    solid = ((cfg.get("initialCondition") or {}).get("solid") or {})
    for entry in solid.values():
        if isinstance(entry, dict) and entry.get("rho") is not None:
            rho = float(entry["rho"])
            break
    if rho is None:
        sp = cfg.get("solidProperties") or {}
        if sp.get("rho") is not None:
            rho = float(sp["rho"])
    if rho is None or rho <= 0.0:
        return None
    return k / (rho * cp)


def scan() -> list[dict]:
    rows = []
    seen_paths: set[str] = set()
    for d in AX_DIRS:
        for p in sorted(glob.glob(os.path.join(d, "**", "*.yaml"), recursive=True)):
            # AX_DIRS overlap on purpose (configs/ and configs/studies/ both feed
            # the glob), so a config under configs/studies/ is reachable twice.
            # Without this dedupe every such row prints twice and the counts lie.
            key = os.path.normcase(os.path.realpath(p))
            if key in seen_paths:
                continue
            seen_paths.add(key)
            try:
                with open(p, encoding="utf-8") as fh:
                    cfg = yaml.safe_load(fh)
            except Exception:                        # noqa: BLE001
                continue
            if not isinstance(cfg, dict):
                continue
            basic = cfg.get("basic") or {}
            if not basic.get("axisym"):
                continue
            scale = lattice_scale(cfg)
            if scale is None:
                continue
            dt, dx = scale
            fields: dict[str, float | None] = {}

            for key, section in (("TF", "thermalPropertiesFluid"),
                                 ("TS", "thermalPropertiesSolid")):
                sec = cfg.get(section) or {}
                if "thermalDiff" not in sec:
                    continue
                alpha = _constant(sec.get("thermalDiff"))
                if alpha is None:
                    alpha = _derived_alpha(cfg, section)
                if alpha is not None:
                    fields[key] = omega_of(alpha, dt, dx)

            species = (cfg.get("chemicalProperties") or {}).get("species") or {}
            for name, sp in species.items():
                if not isinstance(sp, dict):
                    continue
                diff = _constant(sp.get("diffusitivity") or {})
                if diff is not None:
                    fields[f"sp {name}"] = omega_of(diff, dt, dx)

            if not fields:
                continue
            rows.append({
                "path": p,
                "collision": str(basic.get("collision", "?")).lower(),
                "streaming": str(basic.get("streaming", "?")).lower(),
                "fields": fields,
            })
    return rows


def margin(omega: float) -> float:
    """Signed distance below EDGE_LO, in percent of EDGE_LO."""
    return (EDGE_LO - omega) / EDGE_LO * 100.0


def _classify(omega: float) -> str:
    if omega > EDGE_HI:
        return "OUTSIDE (above the measured edge)"
    if omega >= EDGE_LO:
        return "in the measured band"
    return "below the band"


def verify(paths: list[str], derived: dict[str, dict[str, float]]
           ) -> tuple[int, int, int]:
    """Compare the DERIVED tier against the solver's baked rate arrays.

    Two questions, and they are different:

    * **agreement** -- does the text tier reproduce the solver?  This is what
      licenses quoting the fleet table at all.  Compared per field, name-matched.
    * **outside** -- does the solver put any field OUTSIDE (EDGE_LO, EDGE_HI)?
      Reported separately, because "the derived tier is wrong" and "this config
      is past the edge" are different findings and must not be merged.

    BUG THIS FUNCTION GOT WRONG FIRST: it ranked the fields by
    ``max(abs(margin(w)))``, i.e. the field FURTHEST from the edge, and then
    flagged every config because TF at omega ~ 1.35 has a 32 % margin.  The
    field nearest the edge is the one with the largest omega, so the ranking is
    by omega, not by margin magnitude.
    """
    import logging

    import numpy as np

    from LBM.run.runner import SimulationRunner

    log = logging.getLogger("ax_omega_fleet_census")
    log.addHandler(logging.NullHandler())
    agree = disagree = outside = 0
    print("\nMEASURED spot-check (solver's own baked rate arrays):")
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
            runner = SimulationRunner(cfg, log)
            runner._load_all(False)
            lb = runner.lb
        except Exception as exc:                        # noqa: BLE001
            print(f"  {p}\n      LOAD FAILED: {type(exc).__name__}: {exc}")
            disagree += 1
            continue

        got = []
        for label, field in (("TF", lb.s_mrt_q5_TF), ("TS", lb.s_mrt_q5_TS)):
            if field is not None:
                got.append((label, float(np.asarray(
                    field.to_numpy(), dtype=np.float64).ravel()[1])))
        names = [s.name for s in (getattr(lb, "species", None) or [])]
        idx = list(getattr(lb, "_nonfix_sp_idx", []))
        for k, field in enumerate(lb.sp_s_mrt_q5):
            sp_idx = idx[k] if k < len(idx) else k
            nm = names[sp_idx] if sp_idx < len(names) else str(k)
            got.append((f"sp {nm}", float(np.asarray(
                field.to_numpy(), dtype=np.float64).ravel()[1])))

        drow = derived.get(p, {})
        print(f"  {p}")
        cfg_bad = []
        for name, w in sorted(got, key=lambda t: -t[1]):
            d = drow.get(name)
            if d is None:
                delta = "     (not in the derived tier)"
            else:
                delta = f"     derived {d:.6f}  delta {w - d:+.2e}"
                if abs(w - d) > 1e-4:
                    cfg_bad.append(name)
            print(f"      {name:<10} {w:10.6f}  {_classify(w):<28}{delta}")
        closest = max(got, key=lambda t: t[1])
        print(f"      -> closest field {closest[0]} at {closest[1]:.6f} "
              f"({margin(closest[1]):+.4f} % vs the edge)")
        if any(w > EDGE_HI for _, w in got):
            print("      -> HAS A FIELD OUTSIDE THE MEASURED BAND")
            outside += 1
        if cfg_bad:
            disagree += 1
            print(f"      -> DERIVED TIER DISAGREES on {cfg_bad}")
        else:
            agree += 1
    return agree, disagree, outside


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", type=int, default=0,
                    help="build this many configs nearest the edge in-process "
                         "and read their baked rates (0 = derived tier only)")
    ap.add_argument("--top", type=int, default=15,
                    help="rows in the fleet table (default 15)")
    ap.add_argument("--bgk-only", action="store_true",
                    help="restrict to collision: bgk (default: include all)")
    args = ap.parse_args()

    rows = scan()
    if args.bgk_only:
        rows = [r for r in rows if r["collision"] == "bgk"]
    print(f"ax configs with at least one derivable scalar diffusivity: {len(rows)}")
    print(f"collision split: "
          f"{ {c: sum(1 for r in rows if r['collision'] == c) for c in sorted({r['collision'] for r in rows})} }")
    if not rows:
        print("NO ax config scanned -- refusing to report a vacuous census")
        return 2

    flat = []
    for r in rows:
        for field, omega in r["fields"].items():
            flat.append((margin(omega), omega, field, r["path"],
                         r["collision"], r["streaming"]))
    flat.sort(key=lambda t: t[0])
    outside = [t for t in flat if t[1] > EDGE_HI]
    inside = [t for t in flat if t[1] >= EDGE_LO]
    print(f"scalar fields placed: {len(flat)}   "
          f"inside the measured band: {len(inside)}   "
          f"OUTSIDE the band (omega > {EDGE_HI}): {len(outside)}")

    print(f"\nDERIVED fleet table -- {args.top} fields nearest the edge "
          f"(omega* in ({EDGE_LO}, {EDGE_HI})):")
    print(f"  {'margin%':>9}  {'omega':>9}  {'field':<14} {'coll':<5} {'str':<5} config")
    for m, w, field, path, coll, stream in flat[:args.top]:
        flag = "  <== OUTSIDE" if w > EDGE_HI else ""
        print(f"  {m:9.4f}  {w:9.6f}  {field:<14} {coll:<5} {stream:<5} "
              f"{os.path.basename(path)}{flag}")

    if outside:
        print("\nOUTSIDE the measured band (these are the ones that matter):")
        for m, w, field, path, coll, stream in outside:
            print(f"  {m:9.4f}  {w:9.6f}  {field:<14} {coll:<5} {stream:<5} {path}")

    print("\nThis table is DERIVED from config text. Quote the fleet numbers "
          "only after a --verify spot-check agrees.")

    if args.verify:
        paths, seen = [], set()
        for m, w, field, path, coll, stream in flat:
            if path not in seen:
                seen.add(path)
                paths.append(path)
            if len(paths) >= args.verify:
                break
        derived = {r["path"]: r["fields"] for r in rows}
        agree, disagree, outside = verify(paths, derived)
        print(f"\nspot-check: {agree} config(s) where the derived tier matches "
              f"the solver, {disagree} where it does not, "
              f"{outside} with a field OUTSIDE the measured band.")
        if disagree:
            print("  -> the DERIVED tier is not licensed; fix it before quoting "
                  "the fleet table")
            return 1
        return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

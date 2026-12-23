"""Census of the dimensionless Darcy rate ``beta`` over the ax config corpus.

Why this exists
---------------
``darcyExactIntegrator``  replaces the per-step momentum map that the
algebraic implicit Darcy solve actually *realizes* --

    algebraic + Guo trapezoid  ->  A_pade(beta) = (1 - beta/2) / (1 + beta/2)
    exact integrating factor   ->  A_exp(beta)  = exp(-beta)

-- and the two are *not* close in the regime that matters.  ``A_pade`` is
negative for ``beta > 2``: the drag REFLECTS the momentum every step instead of
dissipating it (a period-2 mode), while ``exp(-beta)`` is in (0, 1] and keeps the
same Darcy fixed point ``F/beta``.  ``A_pade`` is what the
"换力形式必测一步实际映射" discipline was written to catch.

So the blast radius of flipping that switch's default is NOT a config list -- it
is ``beta``, and ``beta`` is a product that the lattice chain makes dx-free:

    beta = eps * nu_lu * D_lu
         = eps * (nu_SI * dt / dx^2) * (darcy * dx^2)
         = eps * nu_SI * darcy * dt                  <-- DX cancels

This script computes it per config (pure Python, NO Taichi, NO JIT -- it is safe
to run while solver legs are live) and prints, for each declared drag regime,
the realized one-step factor under both maps plus a verdict:

    OK        beta <= 0.2      the two maps agree to O(beta) (<1 % per step)
    BORDER    0.2 < beta <= 2  measurable per-step difference, still dissipative
    FLIPS     beta > 2         A_pade < 0 -- momentum reflection, a defect

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/ax_drag_beta_census.py
    .venv/Scripts/python.exe scripts/experiments/ax_drag_beta_census.py --json
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

import yaml

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG_GLOBS = ["configs/*.yaml", "configs/studies/*.yaml"]

EPS_FLOOR = 1e-12


def _num(value, default=None):
    """YAML 1.1 parses unsigned ``1e-3`` as a STRING (project memory: probe gotcha)."""
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _scalar_block(cfg):
    """Return (porosity, darcy) pairs for every porous zone the config declares.

    The ax/3D loaders read ``initialCondition.solid.particle`` (single zone) or
    ``initialCondition.solid.zones``/per-zone dicts; both shapes carry
    ``porosity`` / ``darcy`` / ``darcyUdf`` / ``porosityEvolution``.
    """
    solid = ((cfg.get("initialCondition") or {}).get("solid")) or {}
    out = []
    candidates = []
    for key, val in solid.items():
        if isinstance(val, dict):
            candidates.append((key, val))
    if not candidates:
        return out
    for key, blk in candidates:
        if _num(blk.get("porosity")) is None and blk.get("darcyUdf") is None \
                and blk.get("darcy") is None:
            continue
        out.append((key, blk))
    return out


def _viscosity_nu_si(cfg):
    """Kinematic viscosity in m^2/s as the solver stores it (``visco`` chain).

    ``LBM_ax/_io.py:300-311`` -> ``visco = mu * dt / dx**2`` with ``mu`` the
    physical value from ``flowProperties.viscosity.value``.  Only the CONSTANT
    model is censusable; SUTHERLAND/temperature-dependent models are reported as
    such (beta then drifts with T along the leg).
    """
    fp = cfg.get("flowProperties") or {}
    visc = fp.get("viscosity")
    if not isinstance(visc, dict):
        return _num(visc), "viscosity: scalar"
    vtype = str(visc.get("type", "constant")).lower()
    if vtype == "constant":
        return _num(visc.get("value")), vtype
    return None, f"viscosity model: {vtype}"


def _basic(cfg):
    """DX from ``spaceControl``, DT from ``timeControl`` (loader layout)."""
    dx = _num(((cfg.get("spaceControl") or {}).get("DX")))
    dt = _num(((cfg.get("timeControl") or {}).get("DT")))
    return dx, dt


def _model_key(cfg):
    """Declared porous model, whichever section carries it (ax vs 2D/3D keys)."""
    solid = ((cfg.get("initialCondition") or {}).get("solid")) or {}
    for blk in solid.values():
        if isinstance(blk, dict) and blk.get("porousModel"):
            return str(blk["porousModel"])
    pm = (cfg.get("porousMedia") or {})
    return str(pm.get("model", pm.get("porousModel", "-")))


def _is_ax(cfg):
    basic = cfg.get("basic") or {}
    return bool(basic.get("axisym")) or str(basic.get("solverType", "")).lower() in (
        "axisym", "axial", "ax")


def _beta(eps, nu_si, darcy, dt):
    if None in (eps, nu_si, darcy, dt):
        return None
    return eps * nu_si * darcy * dt


def pade(beta):
    return (1.0 - 0.5 * beta) / (1.0 + 0.5 * beta)


def verdict(beta):
    if beta is None:
        return "UNKNOWN"
    if beta <= 0.2:
        return "OK"
    if beta <= 2.0:
        return "BORDER"
    return "FLIPS"


def census(include_all: bool = False):
    rows = []
    for pattern in CONFIG_GLOBS:
        for path in sorted(glob.glob(os.path.join(REPO, pattern))):
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                try:
                    cfg = yaml.safe_load(fh)
                except yaml.YAMLError:
                    continue
            if not isinstance(cfg, dict):
                continue
            if not (include_all or _is_ax(cfg)):
                # the darcyExactIntegrator switch is ax-only; 2D/3D rows are
                # opt-in with --all for the port triage (see the triage doc)
                continue
            dx, dt = _basic(cfg)
            nu, nu_note = _viscosity_nu_si(cfg)
            basic = cfg.get("basic") or {}
            hooks = {k: basic.get(k) for k in
                     ("dragSeedCompensation", "darcyExactIntegrator",
                      "axisDragPhysical")}
            zones = _scalar_block(cfg)
            rel = os.path.relpath(path, REPO).replace("\\", "/")
            if not zones:
                if any(v is not None for v in hooks.values()):
                    rows.append(dict(config=rel, zone="-", eps=None, darcy=None,
                                     beta=None, nu_note=nu_note,
                                     model=_model_key(cfg),
                                     ax=1 if _is_ax(cfg) else 0,
                                     hooks={k: v for k, v in hooks.items()
                                            if v is not None},
                                     note="no porous zone declares darcy/porosity"))
                continue
            for zone, blk in zones:
                eps = _num(blk.get("porosity"))
                darcy = _num(blk.get("darcy"))
                udf = blk.get("darcyUdf")
                evol = bool(blk.get("porosityEvolution", False))
                betas = []
                label = []
                if darcy is not None:
                    betas.append(_beta(eps, nu, darcy, dt))
                    label.append("darcy fixed")
                if udf:
                    # Dc(X) over the conversion range: evaluate at X=0 and X=1
                    for X in (0.0, 1.0):
                        try:
                            dc = eval(str(udf), {"X": X, "eps": eps or 1.0,
                                                 "min": min, "max": max})
                        except Exception:
                            dc = None
                        if dc:
                            betas.append(_beta(eps, nu, dc, dt))
                            label.append(f"darcyUdf X={X}")
                best = [b for b in betas if b is not None]
                bmax = max(best) if best else None
                rows.append(dict(
                    config=rel, zone=zone, model=_model_key(cfg),
                    ax=1 if _is_ax(cfg) else 0,
                    eps=eps, darcy=darcy,
                    darcy_udf=bool(udf), porosity_evolution=evol,
                    nu_si=nu, nu_note=nu_note, dx=dx, dt=dt,
                    beta=bmax, beta_all=[round(b, 6) for b in betas
                                         if b is not None],
                    labels=label,
                    a_pade=(None if bmax is None else pade(bmax)),
                    a_exp=(None if bmax is None else math.exp(-bmax)),
                    hooks={k: v for k, v in hooks.items() if v is not None},
                    verdict=verdict(bmax),
                ))
    return rows


def main():
    include_all = "--all" in sys.argv
    as_json = "--json" in sys.argv
    rows = census(include_all=include_all)
    if as_json:
        print(json.dumps(rows, indent=1, sort_keys=True))
        return
    print(f"ax porous-drag beta census  ({len(rows)} porous zones scanned)")
    print("beta = eps * nu_SI * darcy * dt   (DX cancels; nu from visco chain)")
    print()
    order = {"FLIPS": 0, "BORDER": 1, "OK": 2, "UNKNOWN": 3}
    rows.sort(key=lambda r: (order[r["verdict"]],
                             -(r["beta"] if r["beta"] is not None else -1.0),
                             r["config"]))
    width = max((len(r["config"]) for r in rows), default=8)
    print(f"{'config'.ljust(width)}  {'zone'.ljust(12)}  {'beta':>14}  "
          f"{'A_pade':>9}  {'A_exp':>9}  verdict  model       hooks / notes")
    print("-" * (width + 82))
    for r in rows:
        # A darcyUdf leg is not a point value: the coefficient is re-evaluated
        # over the conversion range every step, so report the SPAN (the verdict
        # is graded on its worst point, which is what the flip sees).
        span = sorted({b for b in r.get("beta_all") or [] if b is not None})
        if not span:
            bs = "-"
        elif len(span) == 1:
            bs = f"{span[0]:.4g}"
        else:
            bs = f"{span[0]:.3g}~{span[-1]:.3g}"
        ap = "-" if r["a_pade"] is None else f"{r['a_pade']:+.4f}"
        ae = "-" if r["a_exp"] is None else f"{r['a_exp']:.3e}"
        hooks = ",".join(f"{k}={v}" for k, v in r["hooks"].items())
        extra = []
        if r.get("darcy_udf"):
            extra.append("darcyUdf")
        if r.get("porosity_evolution"):
            extra.append("porosityEvolution")
        if r["nu_note"].startswith("viscosity model"):
            extra.append(r["nu_note"])
        if r.get("note"):
            extra.append(r["note"])
        # The porous model matters for the flip: the exact exponential covers
        # the LINEAR Darcy term only, so a Forchheimer/spherical drag cell keeps
        # the implicit quadratic solve (see set_drag_exact_integrator's scope).
        model = str(r.get("model") or "-")
        if not r.get("ax"):
            model += "(2d/3d)"
        print(f"{r['config'].ljust(width)}  {str(r['zone'])[:12].ljust(12)}  "
              f"{bs:>14}  {ap:>9}  {ae:>9}  {r['verdict']:<7}  "
              f"{model:<13}  {hooks} {';'.join(extra)}".rstrip())
    n_flip = sum(1 for r in rows if r["verdict"] == "FLIPS")
    n_bord = sum(1 for r in rows if r["verdict"] == "BORDER")
    n_ok = sum(1 for r in rows if r["verdict"] == "OK")
    n_unk = sum(1 for r in rows if r["verdict"] == "UNKNOWN")
    print()
    print(f"totals: FLIPS(beta>2) = {n_flip}   BORDER(0.2<beta<=2) = {n_bord}   "
          f"OK(beta<=0.2) = {n_ok}   UNKNOWN = {n_unk}")
    for flag, label in ((1, "ax    "), (0, "2d/3d")):
        sel = [r for r in rows if bool(r.get("ax")) == bool(flag)]
        if not sel:
            continue
        print(f"  {label}: {len(sel)} zones  "
              f"beta max = {max([r['beta'] for r in sel if r['beta']] or [float('nan')]):.4g}  "
              f"FLIPS/BORDER/OK = "
              f"{sum(r['verdict'] == 'FLIPS' for r in sel)}/"
              f"{sum(r['verdict'] == 'BORDER' for r in sel)}/"
              f"{sum(r['verdict'] == 'OK' for r in sel)}")
    print("ACTIVE self-check: a corpus with zero porous zones would print "
          "totals 0/0/0/0 -- if that happens the scan is broken, not the corpus.")


if __name__ == "__main__":
    main()

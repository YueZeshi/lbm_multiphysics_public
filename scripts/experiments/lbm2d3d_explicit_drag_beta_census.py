"""Host-only census: which 2D/3D configs the explicit-drag stability advisory
will actually speak on, and which stay silent *by construction*.

Why this exists
---------------
The advisory added on (`SharedIOMixin._warn_explicit_drag_stability`)
is warning-only, so it cannot change any archived trajectory -- but "no
trajectory changes" is NOT the same as "no config hears it", and pretending
otherwise would be the same mistake the repo already documents for the ax
advective-window advisory (first version cried wolf on 107/127 porous cases).
So the corpus reading is measured, not assumed: this script recomputes the very
quantity the advisory keys on,

    beta = eps * nu_lu * coefDarcy_lu,
    nu_lu = nu_phys * dt / dx**2,   coefDarcy_lu = coef_phys * dx**2
    ==> beta = eps * nu_phys * dt * coef_phys        (dx cancels EXACTLY)

straight out of every tracked yaml, and reports how many configs are above the
measured edge (beta >= 2), below it, or *undecidable from the config* -- the
last category being the honest one (a UDF permeability, a cell-dependent
viscosity model, a compressible EOS, or a coefficient field that a driver
script composes per zone are all things the advisory itself refuses to guess
about, and this census refuses to guess about them too).

Reads yaml only. No Taichi import, no solver, no JIT -- it is safe to run next
to a live solve and takes seconds.

Usage
-----
    .venv/Scripts/python.exe scripts/experiments/lbm2d3d_explicit_drag_beta_census.py
    ... lbm2d3d_explicit_drag_beta_census.py --verbose     # list every config
    ... lbm2d3d_explicit_drag_beta_census.py --edge=2.0

Output is ASCII (the dev console here is GBK).
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

import yaml

EDGE_DEFAULT = 2.0  # SharedIOMixin.EXPLICIT_DRAG_UNSTABLE_BETA (measured)

#: Mirrors `_config_loader._NUMERIC_STR_RE` / `normalise_numeric_strings`, which
#: is the authority for what the SOLVER sees: YAML 1.1 resolvers (PyYAML and
#: ruamel) only parse scientific notation with a **signed** exponent, so the
#: corpus-shorthand `DX: 1e-3` or `darcy: 6.0e10` arrives as a *string* and the
#: loader converts it to float once at load time.  A census that only accepted
#: `isinstance(x, float)` would therefore report the whole park_macro family as
#: "undecidable" -- a census bug, not a corpus fact (measured on the first run:
#: 20 of 24 undecidable legs died on exactly this key).
_FLOAT_STR_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?$")


def _num(value) -> float | None:
    """A yaml scalar as the loader would hand it to the solver, or None.

    Returns None for absent values and for non-numeric strings -- which in this
    corpus means a **UDF formula** (`darcyUdf: "1/((1-X)/2.5e6 + ...)"`), the
    one case the advisory itself refuses to evaluate on the host.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and _FLOAT_STR_RE.match(value.strip()):
        return float(value.strip())
    return None

# Streaming paths whose drag the probe measured as the explicit map m = 1 - beta
# (scripts/experiments/lbm2d3d_darcy_one_step_map_probe.py).
EXPLICIT_2D = {"ab", "aa", "et"}
EXPLICIT_3D = {"ab", "aa"}  # aa only UNARMED; armed cells take the Pade map

#: Drag channels that are NOT the explicit map, so the advisory must stay quiet
#: on them by construction -- and this census must not file them as "undecidable",
#: because nothing about them is unknown: they were measured, and what the
#: measurement said is "stable, and not this channel".
#:   * ``slbm`` (2D/3D): the only drag is the macro division 1/(1+beta).
#:   * ``darcy-high`` (3D AB): the implicit-force Padé map (1-b/2)/(1+b/2); in 2D
#:     the loader REFUSES the key outright, so such a config never reaches a step.
IMPLICIT_MODELS = {"darcy-high", "darcy_high", "darcyhigh"}

#: poro models whose host-side drag rate IS the measured beta = eps*nu*coef,
#: i.e. the ones :meth:`SharedIOMixin._warn_explicit_drag_stability` accepts.
#: SPHERICAL / ERGUN also carry drag on this channel but their rate is a
#: different expression that has not been measured, so they stay silent --
#: filed here as undecidable, not as silent.
LINEAR_MODELS = {"darcy", "darcy-forchheimer", "darcyforchheimer"}


def implicit_channel_note(model: str, dim: int) -> str:
    if dim == 3:
        return (f"{model}: 3D implicit Pade channel (measured (1-b/2)/(1+b/2)), "
                f"advisory is silent here by design")
    return f"{model}: 2D has no such channel -- the loader raises ValueError, the case never steps"




def tracked_configs() -> list[Path]:
    """git-tracked configs only (an untracked scratch yaml is not corpus)."""
    out = subprocess.run(
        ["git", "ls-files", "configs/*.yaml"],
        capture_output=True, text=True, check=True,
    ).stdout.split()
    return [Path(p) for p in out]


def zones_of(config: dict) -> list[tuple[str, dict]]:
    solid = (config.get("initialCondition") or {}).get("solid") or {}
    found: list[tuple[str, dict]] = []
    if isinstance(solid, dict):
        for name, block in solid.items():
            if isinstance(block, dict):
                found.append((name, block))
    return found


def porosity_of(block: dict) -> float | None:
    """eps for a zone: explicit `porosity`, else 1 - `solid` if scalar."""
    eps = _num(block.get("porosity"))
    if eps is not None:
        return eps
    solid = _num(block.get("solid"))
    if solid is not None:
        return 1.0 - solid
    return None


def analyse(path: Path, edge: float = EDGE_DEFAULT) -> dict:
    """Classify one config. Returns a record with `verdict` in
    speaks / silent / undecidable / implicit-channel / out-of-scope."""
    rec: dict = {"path": str(path), "notes": [], "beta": None}
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8-sig")) or {}
    except Exception as exc:  # noqa: BLE001 - a yaml we cannot read is not corpus
        rec.update(verdict="undecidable", notes=[f"yaml unread: {type(exc).__name__}"])
        return rec

    basic = cfg.get("basic") or {}
    dim = _num(basic.get("dimension"))
    dim = int(dim) if dim is not None else 2
    if basic.get("axisym"):
        rec.update(verdict="out-of-scope", notes=["ax (different kernel family)"])
        return rec
    if dim not in (2, 3):
        rec.update(verdict="out-of-scope", notes=[f"dimension {dim}"])
        return rec

    space = cfg.get("spaceControl") or {}
    time = cfg.get("timeControl") or {}
    flow = cfg.get("flowProperties") or {}
    dx, dt = _num(space.get("DX")), _num(time.get("DT"))
    if dx is None or dt is None:
        rec.update(verdict="undecidable",
                   notes=[f"DX/DT not a numeric scalar (DX={space.get('DX')!r} "
                          f"DT={time.get('DT')!r})"])
        return rec
    rec["dx"], rec["dt"] = dx, dt

    # --- gates the advisory itself imposes, checked in the same order -------
    eos = flow.get("eos")
    if eos != "incompressible":
        rec.update(verdict="undecidable", notes=[f"eos: {eos!r} (kernel divides nu by rho)"])
        return rec
    vblock = flow.get("viscosity") or {}
    if isinstance(vblock, (int, float)) or (
        isinstance(vblock, str) and _FLOAT_STR_RE.match(vblock.strip())
    ):
        vblock = {"type": "constant", "value": vblock}
    vtype = vblock.get("type", "constant")
    if vtype not in ("constant", "none"):
        rec.update(verdict="undecidable", notes=[f"viscosity type: {vtype!r} (nu cell-dependent)"])
        return rec
    nu = _num(vblock.get("value"))
    if nu is None:
        rec.update(verdict="undecidable",
                   notes=[f"viscosity value not scalar ({vblock.get('value')!r})"])
        return rec
    nu_lu = nu * rec["dt"] / rec["dx"] ** 2

    streaming = str(basic.get("streaming", "ab")).lower()
    explicit = EXPLICIT_2D if dim == 2 else EXPLICIT_3D
    if streaming == "slbm":
        rec.update(verdict="implicit-channel", notes=["slbm drag is the implicit division"])
        return rec
    if streaming not in explicit:
        rec.update(verdict="undecidable", notes=[f"streaming {streaming!r} not in the measured set"])
        return rec

    # --- where does the coefficient come from? ------------------------------
    poro_section = cfg.get("porousMedia") or {}
    model = str(poro_section.get("model", "")).lower() or None
    zone_records = [z for z in zones_of(cfg) if z[1].get("porousModel")]
    if not zone_records:
        if not model:
            rec.update(verdict="silent", notes=["no porous drag"])
            return rec
        if model in IMPLICIT_MODELS:
            rec.update(verdict="implicit-channel", notes=[implicit_channel_note(model, dim)])
            return rec
        if model not in LINEAR_MODELS:
            rec.update(verdict="undecidable", notes=[f"porousMedia.model {model!r} unmeasured"])
            return rec
        # porousMedia.darcy is a *lattice* fill and pine_bed-style configs omit
        # the value entirely, letting a driver script write coefDarcy per zone.
        darcy_raw = poro_section.get("darcy")
        darcy = _num(darcy_raw)
        if darcy is None:
            rec.update(
                verdict="undecidable",
                notes=[
                    "porousMedia.model darcy, coefficient composed by a driver script"
                    if darcy_raw is None
                    else f"porousMedia.darcy is a UDF formula ({darcy_raw[:40]!r})"
                ],
            )
            return rec
        eps = 1.0  # no zone porosity declared -> whole-field fill
        beta = eps * nu_lu * darcy  # already LU
        rec["beta"] = beta
        rec.update(verdict="speaks" if beta >= edge else "silent",
                   notes=[f"porousMedia.darcy (LU) {darcy_raw!r} beta={beta:.6g}"])
        return rec

    best = None
    implicit_zones = 0
    for name, block in zone_records:
        pmodel = str(block.get("porousModel", "")).lower()
        if pmodel in IMPLICIT_MODELS:
            implicit_zones += 1
            rec["notes"].append(f"{name}: {implicit_channel_note(pmodel, dim)}")
            continue
        if pmodel not in LINEAR_MODELS:
            rec["notes"].append(f"{name}: model {pmodel!r} not a measured drag rate")
            continue
        eps = porosity_of(block)
        coef_raw = block.get("darcy")
        coef = _num(coef_raw)
        if coef is None:
            rec["notes"].append(
                f"{name}: darcy absent" if coef_raw is None
                else f"{name}: darcy is a UDF formula ({str(coef_raw)[:40]!r})"
            )
            continue
        if eps is None:
            rec["notes"].append(
                f"{name}: porosity not scalar "
                f"(porosity={block.get('porosity')!r} solid={block.get('solid')!r})"
            )
            continue
        beta = eps * nu_lu * coef * rec["dx"] ** 2
        rec["notes"].append(f"{name}: eps={eps:g} coef_phys={coef:g} beta={beta:.4g}")
        if best is None or beta > best[0]:
            best = (beta, name)
    if best is None:
        if implicit_zones == len(zone_records):
            # every drag-bearing zone is on a measured IMPLICIT channel: the
            # advisory has nothing to say and nothing is unknown about it
            rec.update(verdict="implicit-channel", notes=rec["notes"])
            return rec
        rec.update(verdict="undecidable",
                   notes=rec["notes"] or ["no zone has a host-readable linear drag rate"])
        return rec
    rec["beta"] = best[0]
    rec["worst_zone"] = best[1]
    if streaming == "aa" and dim == 3:
        # AA has two realized maps: armed by `materialRole: porous` (Pade, stable)
        # or unarmed on the API path (explicit). Report which the config selects.
        roles = [n for n, b in zones_of(cfg)
                 if str(b.get("materialRole", "")).lower() == "porous"]
        rec["aa_armed"] = bool(roles)
        rec["notes"].append(
            "3D AA: config geometry roles present -> drag cells on the Pade map"
            if roles else "3D AA: no materialRole porous -> explicit 1 - beta"
        )
    rec.update(verdict="speaks" if rec["beta"] >= edge else "silent")
    return rec


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--edge", type=float, default=EDGE_DEFAULT)
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args(argv)

    files = tracked_configs()
    records = [analyse(p, edge=args.edge) for p in files]
    buckets: dict[str, list[dict]] = {}
    for r in records:
        buckets.setdefault(r["verdict"], []).append(r)

    print(f"tracked configs scanned: {len(files)}   (advisory edge beta >= {args.edge:g})")
    for verdict in ("speaks", "silent", "implicit-channel", "undecidable", "out-of-scope"):
        rows = buckets.get(verdict, [])
        print(f"  {verdict:<16} {len(rows):>4}")

    speaks = sorted(buckets.get("speaks", []), key=lambda r: -(r["beta"] or 0.0))
    if speaks:
        print("\nconfigs the advisory will warn on (beta = eps*nu_lu*coefDarcy_lu):")
        for r in speaks:
            print(f"  beta={r['beta']:<12.6g} {r['path']}  [{'; '.join(r['notes'])}]")
    silent_porous = [r for r in buckets.get("silent", [])
                     if any("beta=" in n for n in r["notes"])]
    if silent_porous:
        top = max(silent_porous, key=lambda r: r["beta"] or 0.0)
        print(f"\nsilent with real drag: {len(silent_porous)} configs, "
              f"highest beta = {top['beta']:.6g} ({top['path']})")
    und = buckets.get("undecidable", [])
    if und:
        reasons: dict[str, int] = {}
        for r in und:
            key = r["notes"][0].split("(")[0].split(" ")[0:3]
            reasons[" ".join(key)] = reasons.get(" ".join(key), 0) + 1
        print("\nundecidable-from-yaml reasons (top):")
        for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
            print(f"  {n:>4}  {reason}")
    if args.verbose:
        print("\nall records:")
        for r in sorted(records, key=lambda r: r["path"]):
            print(f"  {r['verdict']:<14} {r['path']} :: {'; '.join(r['notes'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

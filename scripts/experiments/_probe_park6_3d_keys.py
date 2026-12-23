"""Probe which park6 OF-aligned ax keys the 3D loader accepts.

Role: discovery instrument (task: lbm3D pyrolysis six-temperature campaign).
Callers: manual, one-shot.

Starts from ``configs/park6_ofaligned_2026-10-29/T633_park6.yaml`` (the ax leg
the user's six-temperature campaign used), applies only STRUCTURAL 3D rewrites
(dimension, geometry, sphere centre, lateral BCs, sampling points, output
paths), then iteratively runs ``src/cli.py -k`` and removes the single config
key named by each loader error until the config validates (or an unrecognised
error appears).  Every removal is recorded so the residual 3D-vs-ax model gap
can be documented instead of guessed.

Writes ``configs/my_case.yaml`` (gitignored scratch) and prints the removal log.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "configs" / "park6_ofaligned_2026-10-29" / "T633_park6.yaml"
OUT = REPO / "configs" / "my_case.yaml"
CLI = REPO / "src" / "cli.py"
PY = REPO / ".venv" / "Scripts" / "python.exe"

GEOM = [0.053, 0.053, 0.3]
CENTRE = [0.0265, 0.0265, 0.15]
SURFACE = [0.0265, 0.0265, 0.1627]


def structural_3d(cfg):
    """Rewrite only what MUST differ: dimension, geometry, BCs, sampling, paths."""
    b = cfg["basic"]
    b["dimension"] = 3
    b.pop("axisym", None)
    cfg["spaceControl"]["geometry"] = GEOM

    geo = cfg["geometry"]["wood_particle"]
    geo["center"] = CENTRE
    # legacy 2-item [r, z] centre is ax-only; 3D needs all three

    bcs = cfg["boundaryCondition"]
    t = bcs["right"]["thermalFluid"]["value"]
    wall = {
        "flow": {"type": "wall"},
        "thermalFluid": {"type": "fixedValue", "value": t},
        "thermalSolid": {"type": "none"},
        "chemical": {"type": "zeroGradient"},
    }
    # ax left face is the symmetry axis; a 3D box has no axis -> four walls
    for face in ("left", "right", "forward", "back"):
        bcs[face] = json.loads(json.dumps(wall))
    bcs["down"]["flow"]["velocity"] = [0.0, 0.0, 0.01]

    samp = cfg["sampling"]
    for item in samp["items"]:
        if item.get("type") == "point":
            loc = item.get("location")
            if loc and len(loc) == 2:
                z = loc[1]
                item["location"] = [
                    CENTRE[0], CENTRE[1],
                    SURFACE[2] if abs(z - 0.162) < 1e-9 else CENTRE[2],
                ]
    return cfg


def _drop(cfg, dotted):
    parts = dotted.split(".")
    node = cfg
    for p in parts[:-1]:
        if not isinstance(node, dict) or p not in node:
            return False
        node = node[p]
    if isinstance(node, dict) and parts[-1] in node:
        del node[parts[-1]]
        return True
    return False


KEY_RE = re.compile(r"\b([a-zA-Z][A-Za-z0-9]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")


def main():
    cfg = structural_3d(yaml.safe_load(SRC.read_text(encoding="utf-8")))
    removed = []
    for _ in range(60):
        OUT.write_text(
            yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [str(PY), "-X", "utf8", str(CLI), "--verify", "-c", str(OUT)],
            capture_output=True, text=True, encoding="utf-8", cwd=str(REPO),
        )
        out = (proc.stdout or "") + (proc.stderr or "")
        if proc.returncode == 0:
            print(f"OK after {len(removed)} removal(s)")
            break
        # first meaningful error line
        lines = [ln for ln in out.splitlines() if ln.strip()]
        err = next(
            (ln for ln in lines if "Error" in ln or "error" in ln
             or "knob" in ln or "removed" in ln or "not implemented" in ln),
            lines[-1] if lines else "",
        )
        dropped = None
        for cand in KEY_RE.findall(out):
            base = cand.split(".")[0]
            if cand in removed:
                continue
            if _drop(cfg, cand):
                dropped = cand
                break
            if base in cfg or base in ("basic", "flowProperties",
                                       "thermalPropertiesFluid",
                                       "thermalPropertiesSolid",
                                       "chemicalProperties", "radiationProperties"):
                continue
        if dropped is None:
            print("STUCK on unrecognised error:")
            print(out[-3000:])
            return 1
        removed.append(dropped)
        print(f"removed {dropped}")
    else:
        print("gave up after 60 removals")
        return 1
    print("\nremoved keys:")
    for k in removed:
        print("  -", k)
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Emit one park6 3D probe variant from the generated six-temperature twin.

Role: scratch probe generator (lbm3D pyrolysis stability/throughput bisect).
Callers: manual.

Example::

    python scripts/experiments/_park6_3d_probe.py --temp 633 --arch cpu \
        --end 20 --tag incomp --set flowProperties.eos=incompressible

``--set`` patches a dotted path (values parsed as YAML).  Output goes to
``configs/park6_3d_2026-11-01/_probe_<tag>.yaml`` with run paths under
``runs/_probe_3d/<tag>``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
CFG_DIR = REPO / "configs" / "park6_3d_2026-11-01"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=int, required=True)
    ap.add_argument("--arch", default="cpu")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--set", action="append", default=[])
    args = ap.parse_args()

    src = CFG_DIR / f"T{args.temp}_park6_3d.yaml"
    cfg = yaml.safe_load(src.read_text(encoding="utf-8"))
    for item in args.set:
        path, _, raw = item.partition("=")
        value = yaml.safe_load(raw)
        node = cfg
        parts = path.split(".")
        for p in parts[:-1]:
            node = node[p]
        node[parts[-1]] = value

    cfg["basic"]["arch"] = args.arch
    cfg["basic"]["name"] = f"probe_{args.tag}"
    if args.end is not None:
        cfg["timeControl"]["endTime"] = args.end
    root = f"runs/_probe_3d/{args.tag}"
    cfg["outputControl"]["vtk"]["path"] = f"{root}/vtk"
    cfg["outputControl"]["vtk"]["interval"] = 1e9
    cfg["outputControl"]["checkpoint"]["interval"] = 1e9
    cfg["outputControl"]["checkpoint"]["enabled"] = False
    cfg["outputControl"]["snapshot"]["interval"] = 1e9
    cfg["outputControl"]["snapshot"]["path"] = f"{root}/snap.yaml"
    # Keep sampling in its own subdir: sampling.clear wipes output_dir at init, and
    # if it pointed at the run root it would delete the freshly created vtk dir.
    cfg["sampling"]["output_dir"] = f"{root}/sampling"
    cfg["sampling"]["interval"] = 1.0

    # VTK export fires once at step 0 regardless of interval; it does not create
    # the parent dir, so pre-create both the run root and its vtk subdir.
    (REPO / root / "vtk").mkdir(parents=True, exist_ok=True)

    out = CFG_DIR / f"_probe_{args.tag}.yaml"
    out.write_text(
        yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=200),
        encoding="utf-8",
    )
    print(out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

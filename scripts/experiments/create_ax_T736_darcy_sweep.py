"""Create isolated Darcy-high sensitivity cases from Test1 without YAML reserialization."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "benchmarks/park3_ax/ax_T736_park3_test1.yaml"
OUT = ROOT / "benchmarks/park3_ax/darcy_high_sweep"
VALUES = (6e10, 1e9, 1e8, 1e7, 2.5e6)


def main() -> None:
    text = SOURCE.read_text(encoding="utf-8")
    OUT.mkdir(parents=True, exist_ok=True)
    for value in VALUES:
        tag = f"{value:.1e}".replace("+", "")
        output = f"runs/benchmarks/park3_ax/darcy_high_sweep/{tag}"
        case = text.replace("darcy: 6e10", f"darcy: {value:.1e}", 1)
        case = case.replace("runs/benchmarks/park3_ax/ax_T736_park3_v2/", f"{output}/")
        case = case.replace("runs/benchmarks/park3_ax/ax_T736_park3_v2/snapshot.yaml", f"{output}/snapshot.yaml")
        target = OUT / f"ax_T736_darcy_high_{tag}.yaml"
        target.write_text(case, encoding="utf-8", newline="\n")
        print(f"{target.relative_to(ROOT)}: darcy={value:.1e}, output={output}")

    manifest = {
        "values": list(VALUES),
        "configs": [str((OUT / (f"ax_T736_darcy_high_{value:.1e}".replace("+", "") + ".yaml")).relative_to(ROOT)) for value in VALUES],
    }
    (OUT / "sweep_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

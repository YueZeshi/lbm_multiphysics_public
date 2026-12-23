"""Generate and serially run the axisymmetric thin-layer grid family."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from ruamel.yaml import YAML

REPO = Path(__file__).resolve().parents[1]
BASE_CONFIG = REPO / "configs" / "thin_layer_tube_ax_grid_base.yaml"
RUNNER = REPO / "scripts" / "run_thin_layer_ax_grid_case.py"
GRID_SPECS = (
    ("dx500", 5.0e-4),
    ("dx333", 1.0e-3 / 3.0),
    ("dx250", 2.5e-4),
    ("dx200", 2.0e-4),
    ("dx167", 1.0e-3 / 6.0),
    ("dx125", 1.25e-4),
)
REFERENCE_DX = 2.5e-4
REFERENCE_DT = 1.0e-4
JET_VELOCITY_SI = 0.04 * REFERENCE_DX / REFERENCE_DT  # 0.1 m/s（SI；dt 随 dx 同折 ⇒ 各腿同一物理射流）


def _write_config(
    base: dict, tag: str, dx: float, root: Path, seconds: float, arch: str
) -> Path:
    config = dict(base)
    yaml = YAML()
    # Round-trip through YAML-compatible containers so nested edits are isolated.
    config = yaml.load(json.dumps(config))
    dt = REFERENCE_DT * dx / REFERENCE_DX
    config["basic"]["name"] = f"thin_layer_tube_ax_{tag}"
    config["basic"]["arch"] = arch
    config["spaceControl"]["DX"] = dx
    config["timeControl"]["DT"] = dt
    config["timeControl"]["endTime"] = seconds
    config["boundaryCondition"]["down"]["flow"]["velocity"] = [0.0, JET_VELOCITY_SI]
    config["sampling"]["output_dir"] = str(root / tag / "sampling")
    config["outputControl"]["vtk"]["path"] = str(root / tag / "vtk")
    config["outputControl"]["snapshot"]["path"] = str(root / tag / "snapshot.yaml")
    config_path = root / "configs" / f"{tag}.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    with config_path.open("w", encoding="utf-8") as handle:
        yaml.dump(config, handle)
    return config_path


def generate(root: Path, seconds: float, arch: str) -> list[dict]:
    yaml = YAML(typ="safe")
    with BASE_CONFIG.open(encoding="utf-8") as handle:
        base = yaml.load(handle)
    manifest = []
    for tag, dx in GRID_SPECS:
        config_path = _write_config(base, tag, dx, root, seconds, arch)
        dt = REFERENCE_DT * dx / REFERENCE_DX
        manifest.append(
            {
                "tag": tag,
                "dx_m": dx,
                "dt_s": dt,
                "steps": int(round(seconds / dt)),
                "thin_layer_cells": int(round(0.003 / dx)),
                "config": str(config_path),
                "output": str(root / tag),
            }
        )
    with (root / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2)
    return manifest


def run(
    manifest: list[dict],
    diag_interval: float,
    flux_interval: float,
    tags: set[str] | None = None,
) -> None:
    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "TI_CPU_MULTI_THREAD": "0",
            "PYTHONIOENCODING": "utf-8",
        }
    )
    for case in manifest:
        if tags is not None and case["tag"] not in tags:
            continue
        command = [
            sys.executable,
            str(RUNNER),
            "--config",
            case["config"],
            "--out",
            case["output"],
            "--diag-interval",
            str(diag_interval),
            "--flux-interval",
            str(flux_interval),
        ]
        print(f"\n=== {case['tag']} dx={case['dx_m']:.8g} steps={case['steps']} ===", flush=True)
        result = subprocess.run(command, cwd=REPO, env=env)
        if result.returncode != 0:
            raise SystemExit(f"{case['tag']} failed with exit code {result.returncode}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=REPO / "output_thin_layer_ax_grid")
    parser.add_argument("--seconds", type=float, default=90.0)
    parser.add_argument("--diag-interval", type=float, default=0.5)
    parser.add_argument("--flux-interval", type=float, default=0.01)
    parser.add_argument("--arch", choices=("cpu", "gpu"), default="cpu")
    parser.add_argument("--tags", nargs="+", choices=[tag for tag, _ in GRID_SPECS])
    parser.add_argument("--generate-only", action="store_true")
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = generate(root, args.seconds, args.arch)
    if not args.generate_only:
        run(
            manifest,
            args.diag_interval,
            args.flux_interval,
            set(args.tags) if args.tags else None,
        )


if __name__ == "__main__":
    main()

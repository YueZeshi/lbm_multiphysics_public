#!/usr/bin/env python3
"""Compare pyrolysis simulation results from different configurations.

Usage:
    .venv/Scripts/python.exe scripts/experiments/compare_ax_pyrolysis_results.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from LBM.config import load_config


def load_sampling_data(path: Path) -> pd.DataFrame:
    """Load sampling data CSV and normalize column names."""
    if not path.exists():
        print(f"[SKIP] No data at {path}")
        return None

    df = pd.read_csv(path)

    # Normalize column names (handle Windows vs Linux line endings in headers)
    df.columns = [c.strip() for c in df.columns]
    df.columns = [c.lower() for c in df.columns]

    return df


def analyze_conversion(df: pd.DataFrame, name: str):
    """Analyze conversion progress."""
    if df is None:
        return

    print(f"\n{name}:")
    print("=" * 60)

    # Global integrals
    for col in df.columns:
        if 'integral' in col or 'sum' in col or 'global' in col:
            val = df[col].values[-1]  # Last value
            print(f"  {col}: {val:.4e}")

    # Check temperature at center
    if 'ts_center' in df.columns:
        print(f"  TS_center final: {df['ts_center'].values[-1]:.2f} K")
    if 'tf_center' in df.columns:
        print(f"  TF_center final: {df['tf_center'].values[-1]:.2f} K")

    # Conversion percentage
    if 'wood.s' in df.columns:
        initial_wood = df['wood.s'].iloc[0]
        final_wood = df['wood.s'].iloc[-1]
        conv_pct = (1 - final_wood / initial_wood) * 100
        print(f"  Wood conversion: {conv_pct:.2f}%")


def main():
    base_dir = Path("configs")

    configs = [
        ("base_original", "thick_particle_ax_dt5e4.yaml"),
        ("pyro_on", "thick_particle_ax_dt5e4_pyro_on.yaml"),
        # ("tdw_proj_full", "thick_particle_ax_dt5e4_tdw_projection.yaml") was removed on
        #: that config armed the retired TDW key, which is now name-rejected, and the
        # config file was deleted with the feature (docs/devlog//.md,
        # docs/TDW_retired.md). The projection itself survives as flowProperties.pyroVolumeProjection.
        # Keep this file free of the literal retired key name: the retirement gate
        # (tests/axisym/test_ax_variable_sound_speed.py) scans scripts/experiments for it.
    ]

    print("=" * 70)
    print("AX Pyrolysis Simulation Comparison Report")
    print("=" * 70)

    results = {}

    for name, config_file in configs:
        print(f"\nLoading {name}...")

        try:
            cfg = load_config(base_dir / config_file)

            # Try to find sampling output
            sample_dir = base_dir / f"sampling_{name}"
            sample_file = sample_dir / "items.csv"

            if sample_file.exists():
                df = load_sampling_data(sample_file)
                results[name] = df
                analyze_conversion(df, name)
            else:
                print(f"  [No sampling data yet at {sample_file}]")

        except Exception as e:
            print(f"  [Error loading {name}: {e}]")

    # Summary table
    print("\n" + "=" * 70)
    print("SUMMARY TABLE (last time step values)")
    print("=" * 70)

    table_rows = []
    for name, df in results.items():
        if df is None:
            continue

        row = {"name": name}
        for col in df.columns:
            if 'integral' in col.lower() or 'sum' in col.lower():
                val = df[col].iloc[-1]
                row[f"{col}_final"] = val

        if 'ts_center' in df.columns:
            row["ts_center_final"] = df['ts_center'].iloc[-1]

        table_rows.append(row)

    if table_rows:
        summary_df = pd.DataFrame(table_rows)
        print(summary_df.to_string(index=False))


if __name__ == "__main__":
    raise SystemExit(main())

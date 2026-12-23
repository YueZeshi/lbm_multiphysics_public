"""Analyze the Park6 (six-reaction, paper values) 879 K A/B against references.

Role:
    Read the sampling CSVs of the two legs produced by
    ``scripts/experiments/run_park6_ofaligned.py`` (``park6`` = Park 2010 Table 10
    published six reactions, ``m3latest`` = the OF-aligned model-3 leg re-run on
    the same tree), plus the previously delivered aligned 879 K leg, OpenFOAM ax
    and experiment; verify trajectories are complete/finite; emit metrics and a
    six-curve two-panel figure.

    The scientific question: with **physical properties fixed** (same species,
    k, cp, D, radiation, geometry), does the paper's six-reaction network move
    879 K mass loss / centre temperature toward experiment or OF?

Callers:
    Run directly after the two legs finish; writes into
    ``tests/docs/experiments/park6_ofaligned_2026-10-29/``.

Usage:
    python scripts/experiments/park6_ofaligned_analyze.py
    python scripts/experiments/park6_ofaligned_analyze.py --temp 879
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "tests/docs/experiments/park6_ofaligned_2026-10-29"
RUNS = ROOT / "runs/park6_ofaligned_2026-10-29"
PREV = ROOT / "runs/park3_ofaligned_2026-10-28"
REF = ROOT / "data/reference/park_macro_tga"
LEGS = {"park6": "LBM park6 (Table 10 published)", "m3latest": "LBM model-3 (same tree)"}


def read_series(path, digitized=False):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        try:
            rows.append([float(v) for v in next(csv.reader([line]))])
        except (ValueError, StopIteration):
            continue
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or len(data) < 2 or not np.isfinite(data).all():
        raise ValueError(f"Invalid or nonfinite trajectory: {path}")
    if digitized:
        # Raster-digitized polylines contain small time backtracks and repeats.
        data = data[np.argsort(data[:, 0], kind="stable")]
        times, inverse = np.unique(data[:, 0], return_inverse=True)
        values = np.bincount(inverse, weights=data[:, 1]) / np.bincount(inverse)
        data = np.column_stack((times, values))
    if not np.all(np.diff(data[:, 0]) > 0):
        raise ValueError(f"Non-monotone times: {path}")
    return data


def lbm(directory):
    fields = [
        read_series(directory / f"{name}_S_global_integral.csv")
        for name in ("wood", "intermediate", "char")
    ]
    for other in fields[1:]:
        if not np.array_equal(fields[0][:, 0], other[:, 0]):
            raise ValueError(f"Mismatched sampling: {directory}")
    mass = sum(field[:, 1] for field in fields)
    if mass[0] <= 0:
        raise ValueError(f"Empty particle: {directory}")
    centre = read_series(directory / "TS_center_point.csv")
    if not np.array_equal(fields[0][:, 0], centre[:, 0]):
        raise ValueError(f"Mass/temperature timeline mismatch: {directory}")
    gas = {
        name: read_series(directory / f"{name}_S_global_integral.csv")
        for name in ("tar", "syngas")
    }
    return {
        "mass_loss": np.column_stack((fields[0][:, 0], 100 * (1 - mass / mass[0]))),
        "centre": centre,
        "solid_mass": mass,
        "wood": fields[0],
        "gas": gas,
    }


def crossing(data, level=50.0):
    idx = np.flatnonzero(data[:, 1] >= level)
    if not len(idx):
        return None
    j = idx[0]
    return float(data[j, 0] if j == 0 else np.interp(level, data[j - 1 : j + 1, 1], data[j - 1 : j + 1, 0]))


def at_time(data, t):
    return float(np.interp(t, data[:, 0], data[:, 1]))


def rmse(model, observed, window):
    mask = (observed[:, 0] >= window[0]) & (observed[:, 0] <= window[1])
    if not mask.any():
        raise ValueError("No overlapping observations")
    pred = np.interp(observed[mask, 0], model[:, 0], model[:, 1])
    return float(np.sqrt(np.mean((pred - observed[mask, 1]) ** 2)))


def window(models, observed):
    start = max(observed[0, 0], *(m[0, 0] for m in models))
    end = min(observed[-1, 0], *(m[-1, 0] for m in models))
    return float(start), float(end)


def main(temp=879):
    exit_park6 = json.loads((OUT / f"T{temp}_park6_exit.json").read_text(encoding="utf-8"))
    exit_m3 = json.loads((OUT / f"T{temp}_m3latest_exit.json").read_text(encoding="utf-8"))
    for leg, record in (("park6", exit_park6), ("m3latest", exit_m3)):
        if record["returncode"] != 0:
            raise SystemExit(f"[park6] leg {leg} failed: rc={record['returncode']}")
        print(f"[park6] {leg}: {record['wall_seconds']:.0f} s, head "
              f"{record['git_head'][:8]}, dirty={record['git_dirty']}")

    legs = {
        "park6": lbm(RUNS / f"park6_T{temp}" / f"T{temp}"),
        "m3latest": lbm(RUNS / f"m3latest_T{temp}" / f"T{temp}"),
        "previous": lbm(PREV / f"T{temp}"),
    }
    end_times = {
        "park6": exit_park6["config"],
        "m3latest": exit_m3["config"],
    }
    print(f"[park6] configs: {end_times}")

    of_mass = read_series(REF / f"{temp}K/ofax/mass_yields.csv")[:, [0, 5]]
    of_mass[:, 1] = 100 * (1 - of_mass[:, 1])
    of_temp = read_series(REF / f"{temp}K/ofax/temperature_probes_1s.csv")[:, [0, 4]]
    exp_mass = read_series(REF / f"{temp}K/experiment/massdrop_{temp}K_column.csv")
    exp_mass[:, 1] = 100 * (1 - exp_mass[:, 1])
    exp_temp = read_series(REF / f"fig3/park_fig3_T{temp}_center.csv", digitized=True)

    # OF probe file ends in a constant tail the source metadata cannot vouch for;
    # reuse the alignment convention: exclude it from comparative RMSE.
    changes = np.flatnonzero(np.diff(of_temp[:, 1]) != 0)
    verified_end = int(changes[-1] + 1) if len(changes) else len(of_temp) - 1
    of_temp_metric = of_temp[: verified_end + 1]

    mass_window = window([leg["mass_loss"] for leg in legs.values()] + [of_mass], exp_mass)
    temp_window = window([leg["centre"] for leg in legs.values()] + [of_temp_metric], exp_temp)

    series = {
        "park6": (legs["park6"]["mass_loss"], legs["park6"]["centre"], "#9467bd", "-"),
        "m3latest": (legs["m3latest"]["mass_loss"], legs["m3latest"]["centre"], "#d62728", "-"),
        "previous": (legs["previous"]["mass_loss"], legs["previous"]["centre"], "#7f7f7f", ":"),
        "OpenFOAM ax": (of_mass, of_temp, "#ff7f0e", "--"),
        "Experiment": (exp_mass, exp_temp, "black", "-"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for label, (mass, centre, color, style) in series.items():
        axes[0].plot(mass[:, 0], mass[:, 1], color=color, ls=style, lw=1.8, label=label)
        axes[1].plot(centre[:, 0], centre[:, 1], color=color, ls=style, lw=1.8, label=label)
    axes[0].set_xlabel("Time [s]")
    axes[0].set_ylabel("Mass loss [%]")
    axes[0].set_title(f"{temp} K: mass loss (same properties, reaction network only)")
    axes[1].set_xlabel("Time [s]")
    axes[1].set_ylabel("Centre solid temperature [K]")
    axes[1].set_title(f"{temp} K: centre solid temperature")
    for ax in axes:
        ax.set_xlim(0, 500)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle(
        "Park3 879 K: Park 2010 six-reaction (Table 10, published A) vs model-3, "
        "properties unchanged; current solver tree",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / f"comparison_T{temp}.png", dpi=150)
    fig.savefig(OUT / f"comparison_T{temp}.pdf")
    plt.close(fig)

    records = []
    for label, (mass, centre, _color, _style) in series.items():
        is_experiment = label == "Experiment"
        records.append(
            {
                "furnace_K": temp,
                "series": label,
                "t50_s": crossing(mass),
                "mass_loss_pct_at": {str(t): at_time(mass, t) for t in (20, 50, 100, 200, 300, 500)},
                "centre_K_at": {str(t): at_time(centre, t) for t in (20, 50, 100, 200, 300, 500)},
                "centre_peak_K": float(centre[:, 1].max()),
                "centre_crossing_700K_s": crossing(centre, 700.0),
                "mass_rmse_exp_pct": None if is_experiment else rmse(mass, exp_mass, mass_window),
                "centre_rmse_exp_K": None if is_experiment else rmse(centre, exp_temp, temp_window),
                "last_time_s": float(mass[-1, 0]),
            }
        )

    canary = {}
    for leg, data in legs.items():
        solid = data["solid_mass"]
        canary[leg] = {
            "wood_start": float(data["wood"][0, 1]),
            "wood_end": float(data["wood"][-1, 1]),
            "solid_mass_start": float(solid[0]),
            "solid_mass_end": float(solid[-1]),
            "tar_final": float(data["gas"]["tar"][-1, 1]),
            "syngas_final": float(data["gas"]["syngas"][-1, 1]),
            "finite": bool(
                all(np.isfinite(v).all() for v in (data["mass_loss"], data["centre"]))
            ),
            "last_time_s": float(data["mass_loss"][-1, 0]),
        }

    payload = {
        "temp": temp,
        "windows": {"mass": mass_window, "temperature": temp_window},
        "of_constant_tail_start_s": float(of_temp[verified_end, 0]),
        "records": records,
        "canary": canary,
        "evidence": {
            name: hashlib.sha256((OUT / f"T{temp}_{name}_exit.json").read_bytes()).hexdigest()
            for name in ("park6", "m3latest")
        },
    }
    (OUT / f"metrics_T{temp}.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    with (OUT / f"metrics_T{temp}.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(json.dumps(records, indent=2, ensure_ascii=False))
    return payload


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--temp", type=int, default=879)
    main(ap.parse_args().temp)

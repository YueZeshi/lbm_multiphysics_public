"""Analyze scalar and field convergence for the thin-layer axisymmetric grid family."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

METRICS = (
    "conversion",
    "char_mf",
    "tar_total_mf",
    "syngas_total_mf",
    "peak_TS_K",
    "peak_TS_time_s",
    "peak_TS_r_m",
    "peak_TS_z_m",
    "t10_s",
    "t50_s",
    "t90_s",
    "t99_s",
    "mass_closure",
    "unresolved_mass_fraction",
    "balanced_tar_total_mf",
    "balanced_syngas_total_mf",
)
FIELD_NAMES = ("TF", "TS", "wood", "char", "vz")
CURVE_METRICS = ("conversion", "TS_axis_K", "TS_wall_K", "char_mf", "tar", "syngas")
GRID_INDEPENDENCE_LIMITS = {
    "conversion": 0.005,
    "t50_s": 0.005,
    "t90_s": 0.005,
    "peak_TS_K": 0.005,
    "char_mf": 0.02,
    "tar_total_mf": 0.02,
    "syngas_total_mf": 0.02,
}


def _normalize_summary(summary: dict) -> dict:
    initial = summary["initial_wood_kg"]
    final = summary["final_masses_kg"]
    escaped = summary.get("escaped_masses_kg", {"tar": 0.0, "syngas": 0.0})
    escaped_total = max(0.0, initial - sum(final.values()))
    ratio_total = max(0.0, escaped.get("tar", 0.0)) + max(0.0, escaped.get("syngas", 0.0))
    if ratio_total > 0.0:
        balanced = {
            name: escaped_total * max(0.0, escaped.get(name, 0.0)) / ratio_total
            for name in ("tar", "syngas")
        }
    else:
        balanced = {"tar": 0.0, "syngas": escaped_total}
    summary["balanced_escaped_masses_kg"] = balanced
    summary.setdefault(
        "tar_total_mf", (final["tar"] + balanced["tar"]) / initial
    )
    summary.setdefault(
        "syngas_total_mf", (final["syngas"] + balanced["syngas"]) / initial
    )
    summary.setdefault(
        "balanced_tar_total_mf", (final["tar"] + balanced["tar"]) / initial
    )
    summary.setdefault(
        "balanced_syngas_total_mf", (final["syngas"] + balanced["syngas"]) / initial
    )

    timeseries = Path(summary["timeseries"])
    if timeseries.exists():
        with timeseries.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        if rows and "peak_TS_time_s" not in summary:
            peaks = [max(float(row["TS_axis_K"]), float(row["TS_wall_K"])) for row in rows]
            index = int(np.argmax(peaks))
            summary["peak_TS_K"] = peaks[index]
            summary["peak_TS_time_s"] = float(rows[index]["t_s"])
        if rows:
            summary["peak_TS_near_upper_bound"] = summary["peak_TS_K"] >= 1295.0
    return summary


def _interior_mask(reference, name: str) -> np.ndarray:
    solid = reference["solid"] > 0.0
    wood = reference["wood"] > 0.0
    if name in ("TS", "wood", "char"):
        mask = wood.copy()
    elif name == "vz":
        mask = ~solid
    else:
        mask = np.ones_like(solid, dtype=bool)
    if mask.shape[0] > 2 and mask.shape[1] > 2:
        core = mask.copy()
        core[1:-1, 1:-1] &= (
            mask[:-2, 1:-1]
            & mask[2:, 1:-1]
            & mask[1:-1, :-2]
            & mask[1:-1, 2:]
        )
        mask = core
    return mask


def _relative(value: float | None, reference: float | None) -> float | None:
    if value is None or reference is None or abs(reference) < 1e-30:
        return None
    return abs(value - reference) / abs(reference)


def _bilinear(field: np.ndarray, r: np.ndarray, z: np.ndarray, rq: np.ndarray, zq: np.ndarray) -> np.ndarray:
    radial = np.empty((len(rq), field.shape[1]), dtype=np.float64)
    for column in range(field.shape[1]):
        radial[:, column] = np.interp(rq, r, field[:, column])
    result = np.empty((len(rq), len(zq)), dtype=np.float64)
    for row in range(len(rq)):
        result[row] = np.interp(zq, z, radial[row])
    return result


def _field_errors(case_path: Path, reference_path: Path) -> dict:
    case = np.load(case_path)
    reference = np.load(reference_path)
    rq = reference["r"]
    zq = reference["z"]
    ring = rq[:, None]
    errors = {}
    for name in FIELD_NAMES:
        candidate = _bilinear(case[name], case["r"], case["z"], rq, zq)
        target = reference[name].astype(np.float64)
        diff = candidate - target
        weight = np.broadcast_to(ring, diff.shape).copy()
        if name == "TS":
            weight *= reference["solid"] > 0.0
        interior_weight = weight * _interior_mask(reference, name)
        denom_l1 = np.sum(np.abs(target) * weight)
        denom_l2 = np.sqrt(np.sum(target**2 * weight))
        interior_l2 = np.sqrt(np.sum(diff**2 * interior_weight))
        interior_denom = np.sqrt(np.sum(target**2 * interior_weight))
        errors[name] = {
            "L1_rel": float(np.sum(np.abs(diff) * weight) / max(denom_l1, 1e-30)),
            "L2_rel": float(np.sqrt(np.sum(diff**2 * weight)) / max(denom_l2, 1e-30)),
            "L2_interior_rel": float(interior_l2 / max(interior_denom, 1e-30)),
            "Linf_abs": float(np.max(np.abs(diff))),
        }
    return errors


def _load_timeseries(path: Path) -> dict[str, np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError(f"empty timeseries: {path}")
    return {
        name: np.asarray([float(row[name]) for row in rows], dtype=np.float64)
        for name in rows[0]
    }


def _curve_errors(coarse: dict, fine: dict) -> dict:
    coarse_data = _load_timeseries(Path(coarse["timeseries"]))
    fine_data = _load_timeseries(Path(fine["timeseries"]))
    fine_t = fine_data["t_s"]
    errors = {}
    for name in CURVE_METRICS:
        diff = np.interp(fine_t, coarse_data["t_s"], coarse_data[name]) - fine_data[name]
        errors[name] = {
            "RMS_abs": float(np.sqrt(np.mean(diff**2))),
            "Linf_abs": float(np.max(np.abs(diff))),
        }
    return errors


def _grid_independence(adjacent: list[dict], cases: list[dict]) -> dict:
    latest = adjacent[-1]
    previous = adjacent[-2] if len(adjacent) > 1 else None
    checks = {
        name: latest["relative_changes"].get(name) is not None
        and latest["relative_changes"][name] <= limit
        for name, limit in GRID_INDEPENDENCE_LIMITS.items()
    }
    closure_error = abs(cases[-1]["mass_closure"] - 1.0)
    checks["mass_closure"] = closure_error <= 0.01
    contraction = {}
    if previous is not None:
        for name in CURVE_METRICS:
            old = previous["curve_errors"][name]["RMS_abs"]
            new = latest["curve_errors"][name]["RMS_abs"]
            contraction[name] = None if old <= 1e-30 else new / old
    return {
        "satisfied": all(checks.values()) and all(
            ratio is None or ratio < 1.0 for ratio in contraction.values()
        ),
        "checks": checks,
        "limits": GRID_INDEPENDENCE_LIMITS,
        "finest_mass_closure_error": closure_error,
        "latest_to_previous_curve_rms_ratio": contraction,
    }


def analyze(root: Path) -> dict:
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    cases = []
    for entry in manifest:
        summary_path = Path(entry["output"]) / "summary.json"
        if not summary_path.exists():
            continue
        summary = _normalize_summary(json.loads(summary_path.read_text(encoding="utf-8")))
        summary["tag"] = entry["tag"]
        cases.append(summary)
    if len(cases) < 2:
        raise RuntimeError("at least two completed grid cases are required")

    cases.sort(key=lambda item: item["dx_m"], reverse=True)
    reference = min(cases, key=lambda item: item["dx_m"])
    for case in cases:
        case["relative_to_finest"] = {
            metric: _relative(case.get(metric), reference.get(metric)) for metric in METRICS
        }
        case["field_errors_to_finest"] = (
            {
                name: {
                    "L1_rel": 0.0,
                    "L2_rel": 0.0,
                    "L2_interior_rel": 0.0,
                    "Linf_abs": 0.0,
                }
                for name in FIELD_NAMES
            }
            if case is reference
            else _field_errors(Path(case["fields"]), Path(reference["fields"]))
        )

    adjacent = []
    for coarse, fine in zip(cases, cases[1:]):
        adjacent.append(
            {
                "coarse_tag": coarse["tag"],
                "fine_tag": fine["tag"],
                "relative_changes": {
                    metric: _relative(coarse.get(metric), fine.get(metric))
                    for metric in METRICS
                },
                "curve_errors": _curve_errors(coarse, fine),
                "hotspot_shift_m": {
                    "dr": (
                        None
                        if coarse.get("peak_TS_r_m") is None or fine.get("peak_TS_r_m") is None
                        else abs(coarse["peak_TS_r_m"] - fine["peak_TS_r_m"])
                    ),
                    "dz": (
                        None
                        if coarse.get("peak_TS_z_m") is None or fine.get("peak_TS_z_m") is None
                        else abs(coarse["peak_TS_z_m"] - fine["peak_TS_z_m"])
                    ),
                },
            }
        )
    result = {
        "reference_tag": reference["tag"],
        "cases": cases,
        "adjacent": adjacent,
        "grid_independence": _grid_independence(adjacent, cases),
    }
    (root / "convergence_summary.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    dx_mm = np.array([case["dx_m"] * 1e3 for case in cases])
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].plot(dx_mm, [case["conversion"] for case in cases], "o-", label="X")
    axes[0, 0].plot(dx_mm, [case["char_mf"] for case in cases], "s-", label="char")
    axes[0, 0].invert_xaxis()
    axes[0, 0].set(xlabel="DX (mm)", title="Final conversion and char yield")
    axes[0, 0].legend()

    for metric in ("t10_s", "t50_s", "t90_s", "t99_s"):
        values = [np.nan if case[metric] is None else case[metric] for case in cases]
        axes[0, 1].plot(dx_mm, values, "o-", label=metric)
    axes[0, 1].invert_xaxis()
    axes[0, 1].set(xlabel="DX (mm)", ylabel="time (s)", title="Conversion times")
    axes[0, 1].legend()

    axes[1, 0].plot(dx_mm, [case["peak_TS_K"] for case in cases], "o-")
    axes[1, 0].invert_xaxis()
    axes[1, 0].set(xlabel="DX (mm)", ylabel="K", title="Peak biomass-layer TS")

    for name in FIELD_NAMES:
        axes[1, 1].semilogy(
            dx_mm,
            [max(case["field_errors_to_finest"][name]["L2_rel"], 1e-12) for case in cases],
            "o-",
            label=name,
        )
    axes[1, 1].invert_xaxis()
    axes[1, 1].set(xlabel="DX (mm)", ylabel="relative L2", title="Field error vs finest")
    axes[1, 1].legend()
    fig.tight_layout()
    fig.savefig(root / "grid_convergence.png", dpi=160)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("output_thin_layer_ax_grid"))
    args = parser.parse_args()
    result = analyze(args.root.resolve())
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

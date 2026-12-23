"""Role: build probe configs that arm the pyrolysis volume projection on the 6e10 lane.

Callers: run by hand (``python scripts/experiments/create_ax_T736_darcy_proj_probe.py``)
         before ``run_ax_T736_darcy_case.py``; the 736 K park3 darcy-high divergence
         investigation (````).

WHY THIS EXISTS.  The darcy-high sweep says every leg with ``darcy >= 1e8`` dies at
t ~= 150 s, and the run logs place the failure at the moment ``tmax`` crosses ~783 K
(736 -> 743 -> 759 -> 786 -> 840 -> 1057 -> 3444 K, then ``vmax`` hits the 0.3 limiter
and ``RHO`` ranges to 8603).  That is exactly the failure the loader names for a
strict mass-source leg with the projection unset
(``_config_loader.py``: "hot legs >= 783 K are known to overload the pressure carrier
without it"), and our benchmark configs never set ``basic.pyroVolumeProjection``.

Three probe legs, all on the 6e10 config (worst case), ``endTime`` cut to 300 s so a
probe costs ~5 min instead of ~10:

* ``6e10_proj_mob_exp``  projection + Darcy-capacity mobility + thermal expansion
* ``6e10_proj_mob``      projection + mobility (no expansion)
* ``6e10_proj_nomob``    projection only (control: is the mobility throttle needed?)

Text surgery only (AGENTS R50): read-modify-write with explicit ``utf-8``, LF kept,
no YAML round-trip.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "benchmarks/park3_ax/darcy_high_sweep/ax_T736_darcy_high_6.0e10.yaml"
OUT_DIR = ROOT / "benchmarks/park3_ax/darcy_high_proj"
RUN_ROOT = "runs/benchmarks/park3_ax/darcy_high_proj"

# tag -> (mobility, expansion)
LEGS: dict[str, tuple[bool, bool]] = {
    "6e10_proj_mob_exp": (True, True),
    "6e10_proj_mob": (True, False),
    "6e10_proj_nomob": (False, False),
}

END_TIME_S = 300
PROJ_ITERS = 200          # Jacobi sweeps for the Poisson solve (default 300)
# anchor = the base config's own name line: `basic.scalarStreamMode` was removed
# (per-link closure is the only one), so the probe block is inserted there instead.
BASE_RUN = "runs/benchmarks/park3_ax/darcy_high_sweep/6.0e10/"
BASE_NAME = "  name: ax_T736_park3\n"
ANCHOR = BASE_NAME


def build(tag: str, mobility: bool, expansion: bool) -> Path:
    text = BASE.read_text(encoding="utf-8")
    for marker in (ANCHOR, BASE_RUN, BASE_NAME, "  endTime: 800"):
        if marker not in text:
            raise RuntimeError(
                f"base config changed: marker {marker!r} not found in {BASE} — "
                "fix this surgery script instead of guessing"
            )

    block = [
        "  # --- probe: pyrolysis volume projection (this script) ---",
        "  pyroVolumeProjection: true",
        "  pyroVolumeProjectionDemand: source",
        f"  pyroVolumeProjectionIters: {PROJ_ITERS}",
        f"  pyroVolumeProjectionMobility: {'true' if mobility else 'false'}",
    ]
    if expansion:
        block.append("  pyroVolumeExpansion: true")
    block.append("")

    text = text.replace(ANCHOR, ANCHOR + "\n".join(block) + "\n", 1)
    text = text.replace("  endTime: 800", f"  endTime: {END_TIME_S}", 1)
    text = text.replace(BASE_NAME, f"  name: ax_T736_darcy_proj_{tag}\n", 1)
    text = text.replace(BASE_RUN, f"{RUN_ROOT}/{tag}/")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"ax_T736_{tag}.yaml"
    path.write_text(text, encoding="utf-8", newline="")
    return path


def main() -> None:
    for tag, (mobility, expansion) in LEGS.items():
        path = build(tag, mobility, expansion)
        print(f"wrote {path.relative_to(ROOT)}  mobility={mobility} expansion={expansion}")


if __name__ == "__main__":
    main()

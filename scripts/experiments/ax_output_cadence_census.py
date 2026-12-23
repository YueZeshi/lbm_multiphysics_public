"""ax_output_cadence_census.py -- find ax configs whose declared output cadence
cannot produce what a reader would assume it produces.

Two independent predicates, both computed from config TEXT (no solver, no JIT):

``A``  ``outputControl.vtk.interval`` and ``outputControl.log.interval`` are in
       **SECONDS**, not lattice steps.  A config whose interval exceeds the run
       length therefore writes only the step-0 field and prints only the t=0
       progress line, while looking perfectly configured.

``B``  RETIRED 2026-11-15.  It used to flag ``sampling`` items of type
       ``outlet_flux`` on a directed-open flow z face with
       ``thermalFluid: zeroGradient`` while ``flowProperties.openZScalarBC`` was
       unset -- the trigger of the permanent cold sink at the outlet column and
       of the unrepaired species export account (ledger #18).  The transparent
       closure is now the standard path and the key is retired, so that
       exposure class is EMPTY BY CONSTRUCTION: there is no config to flag, and
       a census reporting "0 exposed" would be measuring its own predicate
       rather than the tree.  What remains worth checking is ``A``.

Every count is printed next to the number of configs scanned, because a gate
that reads nothing must not report a green number (repo rule: "a gate must
prove it read something").

Usage
-----
    python scripts/experiments/ax_output_cadence_census.py
    python scripts/experiments/ax_output_cadence_census.py --limit 10

Exit: 0 always (this is a census, not a pass/fail gate).  2 if no ax config was
scanned at all, which is the vacuous case.
"""
from __future__ import annotations

import argparse
import glob
import os

import yaml

AX_DIRS = ("configs", "configs/studies")

#: flow face types the loader treats as "directed open" (BC_FLOW.inlet ..
#: outlet_convective plus pressure_inlet/outlet), i.e. the faces where the D2Q5
#: missing-population slot would have no writer at all.  The transparent closure
#: now covers every one of them, so this set is kept only to document what the
#: retired [B] predicate used to look for.
OPEN_FLOW = {
    "inlet", "outlet", "outlet_pressure", "inlet_flow",
    "outlet_convective", "pressure_inlet", "pressure_outlet",
}

Z_FACES = ("down", "up")


def scan() -> list[tuple[str, dict, dict]]:
    paths: list[str] = []
    for d in AX_DIRS:
        paths += sorted(glob.glob(os.path.join(d, "**", "*.yaml"), recursive=True))
    rows = []
    for p in paths:
        try:
            with open(p, encoding="utf-8") as fh:
                cfg = yaml.safe_load(fh)
        except Exception:            # noqa: BLE001 - census must not die on one file
            continue
        if not isinstance(cfg, dict):
            continue
        basic = cfg.get("basic") or {}
        if not basic.get("axisym"):
            continue
        rows.append((p, cfg, basic))
    return rows


def _run_length_lu(cfg: dict) -> float | None:
    tc = cfg.get("timeControl") or {}
    dt = tc.get("DT") or tc.get("dt")
    t1 = tc.get("endTime")
    t0 = tc.get("startTime", 0.0) or 0.0
    if not dt or t1 is None:
        return None
    return abs(float(t1) - float(t0)) / float(dt)


def frames_in_run(cfg: dict, interval) -> float | None:
    """How many post-step-0 frames a cadence produces (interval is SECONDS)."""
    nlu = _run_length_lu(cfg)
    if nlu is None or interval is None:
        return None
    tc = cfg.get("timeControl") or {}
    dt = float(tc.get("DT") or tc.get("dt"))
    step_iv = int(round(float(interval) / dt))
    if step_iv <= 0:
        return 0.0
    return nlu / step_iv


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=25,
                    help="rows printed per section (default 25)")
    args = ap.parse_args()

    rows = scan()
    print(f"ax configs scanned: {len(rows)}   (yaml under {AX_DIRS})")
    if not rows:
        print("NO ax config scanned -- refusing to report a vacuous census")
        return 2

    # -- A: output cadence that cannot emit a series ------------------------
    dead_vtk, dead_log, no_ckpt = [], [], []
    for p, cfg, _ in rows:
        oc = cfg.get("outputControl") or {}
        f = frames_in_run(cfg, (oc.get("vtk") or {}).get("interval"))
        if f is not None and f < 2:
            dead_vtk.append((p, oc["vtk"]["interval"], f))
        lf = frames_in_run(cfg, (oc.get("log") or {}).get("interval"))
        if lf is not None and lf < 2:
            dead_log.append((p, oc["log"]["interval"], lf))
        if not (oc.get("checkpoint") or {}).get("enabled"):
            no_ckpt.append(p)

    print(f"\n[A1] vtk interval is SECONDS and yields < 2 frames : "
          f"{len(dead_vtk)} / {len(rows)}")
    for p, iv, f in dead_vtk[:args.limit]:
        print(f"      {p}  interval={iv}s  frames={f:.3g}")
    if len(dead_vtk) > args.limit:
        print(f"      ... and {len(dead_vtk) - args.limit} more")
    print(f"[A2] log interval is SECONDS and yields < 2 lines  : "
          f"{len(dead_log)} / {len(rows)}")
    for p, iv, f in dead_log[:args.limit]:
        print(f"      {p}  interval={iv}s  lines={f:.3g}")
    if len(dead_log) > args.limit:
        print(f"      ... and {len(dead_log) - args.limit} more")
    print(f"[A3] no outputControl.checkpoint block (no npz state): "
          f"{len(no_ckpt)} / {len(rows)}")

    # -- B: RETIRED -- the exposure class it measured no longer exists ---------
    # The clamp it used to run (`skip if openZScalarBC is set`) can never hold
    # now, so the loop below would collect EVERY open-face config and report it
    # as "exposed to the sink" when the sink is gone.  A census that mislabels
    # its own population is worse than no census, so the section states the
    # retirement instead of counting.
    open_faces = [
        p for p, cfg, _ in rows
        if any(((cfg.get("boundaryCondition") or {}).get(f) or {}).get("flow", {})
               .get("type") in OPEN_FLOW
               and ((cfg.get("boundaryCondition") or {}).get(f) or {})
               .get("thermalFluid", {}).get("type") == "zeroGradient"
               for f in Z_FACES)
    ]
    print(f"\n[B] RETIRED: the outlet-column cold-sink exposure class is empty by "
          f"construction (transparent closure is standard). {len(open_faces)} / "
          f"{len(rows)} configs run an open z face with a zeroGradient scalar "
          "face, and all of them now get the closure.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

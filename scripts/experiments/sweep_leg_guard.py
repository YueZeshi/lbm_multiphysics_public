"""Read a sampling dir only if it holds the run you think it does.

The failure this prevents, three times over today: a config-path rewrite that
missed part of its targets sent a sweep leg into an ARCHIVED sampling directory.
Nothing raised. The files were well-formed, the numbers were plausible, and the
damage was only visible afterwards by reading the `#` header and noticing it names
a different run.

`read()` therefore checks the header against the expected run name and refuses
rather than returning data. The refusal is loud because a leg silently swapped
with another temperature is a 5-8 % error in a yield comparison that then reads
as physics.

The header check is the ONLY thing this can do -- it cannot tell whether the run
was complete -- so completion is checked separately by the caller against its own
endTime, and both facts are printed together.

Usage:
    from sweep_leg_guard import read_series
    t, v = read_series(Path("sampling_gpuT783"), "wood_S_global_integral",
                       expect_run="ax688_gpu_T783")
"""
from __future__ import annotations

import csv
import re
from pathlib import Path


class WrongLeg(RuntimeError):
    """The sampling directory holds a different run than the one requested."""


def header_run(d: Path) -> str | None:
    """The run name the exporter stamped into the first '#' line, if present.

    Reads ANY sampling CSV, not just `wood_S_global_integral`: every exporter in
    this package stamps the same `#,"LBM simulation: <run>, dx=..."` line, so a
    leg that carries only point probes is still identifiable.  The previous
    single-stem form did not fail silently on such a leg -- `check_leg` refuses
    when it finds no run name, which is loud -- but it refused a directory it
    could in fact have identified.
    """
    for p in sorted(d.glob("*.csv")):
        try:
            first = p.read_text(encoding="utf-8-sig").splitlines()[0]
        except (OSError, IndexError, UnicodeDecodeError):
            continue
        m = re.search(r'LBM simulation:\s*([^,]+)', first)
        if m:
            return m.group(1).strip()
    return None


def check_leg(d: Path, expect_run: str | None) -> str:
    """Raise unless the directory's header names `expect_run`."""
    got = header_run(d)
    if expect_run is None:
        return got or ""
    if got is None:
        raise WrongLeg(
            f"{d}: no run name in the header, cannot confirm it is {expect_run!r}")
    if got != expect_run:
        raise WrongLeg(
            f"{d}: holds run {got!r}, not {expect_run!r}.\n"
            f"  This directory was overwritten by another leg. Do not compare it\n"
            f"  against {expect_run} -- the numbers are a different temperature.")
    return got


def read_series(d: Path, stem: str, expect_run: str | None = None):
    """(t, values) from one sampling CSV, or (None, None) if absent.

    Pass `expect_run` to arm the header check.  Without it this function cannot
    tell an overwritten directory from a correct one -- and on that
    cost the pre-fix half of a designed A/B pair: `ax_ofcp_T688_paperprop` and
    `ax_ofcp_T688_paperprop_radfix` shared `outputControl.vtk.path`,
    `sampling.output_dir` and `checkpoint.path`, and the second leg's
    `clear: true` deleted the first leg's frames and rewrote its CSVs.  The
    arithmetic in this file was already correct; it was simply never asked.
    """
    if expect_run is not None:
        check_leg(d, expect_run)
    hits = sorted(d.glob(f"{stem}*.csv"))
    if not hits:
        return None, None
    rows = list(csv.DictReader(
        [ln for ln in hits[0].read_text(encoding="utf-8-sig").splitlines()
         if not ln.startswith("#")]))
    if not rows:
        return None, None
    cols = [k for k in rows[0] if k]
    tc = next((c for c in cols if c.lower().startswith("t")), cols[0])
    vc = next((c for c in cols if c != tc), None)
    return ([float(r[tc]) for r in rows], [float(r[vc]) for r in rows])


def solid_state(d: Path, expect_run: str | None = None):
    """wood / char / intermediate inventories plus the solid total, all /m0.

    Returns None if the leg is absent or holds the wrong run -- a wrong leg is a
    hard stop, not a warning, because every downstream number inherits it.
    """
    check_leg(d, expect_run)
    _, w = read_series(d, "wood_S_global_integral")
    if not w:
        return None
    _, c = read_series(d, "char_S_global_integral")
    _, i = read_series(d, "intermediate_S_global_integral")
    m0 = w[0]
    return {
        "m0": m0,
        "wood": w[-1] / m0,
        "char": c[-1] / m0,
        "inter": i[-1] / m0,
        "Ys": (w[-1] + c[-1] + i[-1]) / m0,
        "inter_over_char": (i[-1] / c[-1]) if c[-1] else float("inf"),
        "n": len(w),
    }


def _self_test() -> int:
    """Prove the guard has teeth, on synthetic legs, with no solver and no JIT.

    Four probes, each one a way the guard could be a decoration:

      1. a matching leg passes;
      2. a mismatched leg RAISES (the overwrite case that actually happened);
      3. `read_series(expect_run=...)` inherits the refusal -- the arming is what
         was missing, so this is the probe that would have caught;
      4. a probe-only leg (no `wood_S_global_integral`) is still identified, so
         the guard does not refuse directories it can read.

    Also asserts the negative direction: with `expect_run=None` the same
    mismatched leg is read without complaint, so probe 2 is testing the guard and
    not an always-raising function.
    """
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from workspace_tmp import scratch_dir

    d = scratch_dir("leg_guard_selftest")
    (d / "TS_center_point.csv").write_text(
        '#,"LBM simulation: RUN_A, dx=0.001, dt=0.005, nx=54, ny=300, nz=300"\n'
        "t (s),TS_center (K)\n0.0,3.05e+02\n5.0,3.10e+02\n", encoding="utf-8")
    (d / "wood_S_global_integral.csv").write_text(
        '#,"LBM simulation: RUN_A, dx=0.001, dt=0.005, nx=54, ny=300, nz=300"\n'
        "t (s),wood_S\n0.0,5.405555e-03\n5.0,5.405554e-03\n", encoding="utf-8")
    (d / "probeonly").mkdir()
    (d / "probeonly" / "TS_center_point.csv").write_text(
        '#,"LBM simulation: RUN_A, dx=0.001, dt=0.005"\nt (s),TS_center (K)\n0.0,3.05e+02\n',
        encoding="utf-8")

    fails = []

    def probe(n, cond, why):
        print(f"  [{n}] {'PASS' if cond else 'FAIL'}  {why}")
        if not cond:
            fails.append(n)

    got = check_leg(d, "RUN_A")
    probe(1, got == "RUN_A", "a matching leg is accepted")
    try:
        check_leg(d, "RUN_B")
        probe(2, False, "a mismatched leg must raise")
    except WrongLeg:
        probe(2, True, "a mismatched leg raises WrongLeg (the overwrite case)")
    try:
        read_series(d, "TS_center_point", expect_run="RUN_B")
        probe(3, False, "read_series(expect_run=...) must inherit the refusal")
    except WrongLeg:
        probe(3, True, "read_series(expect_run=...) inherits the refusal")
    probe(4, header_run(d / "probeonly") == "RUN_A",
          "a probe-only leg is still identified")
    t, v = read_series(d, "TS_center_point", expect_run="RUN_A")
    probe(5, t == [0.0, 5.0] and abs(v[1] - 310.0) < 1e-9,
          "the accepted leg returns its data")
    t2, _ = read_series(d, "TS_center_point")          # unarmed
    probe(6, t2 == [0.0, 5.0], "unarmed read still works (the probe-2 negative)")

    print(f"  -> {len(fails)} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    import sys

    if "--self-test" in sys.argv:
        raise SystemExit(_self_test())

    ROOT = Path(__file__).resolve().parent.parent.parent
    targets = sys.argv[1:] or ["688", "736", "783", "831", "879", "633"]
    print(f"{'leg':>6s} {'run in header':<34s} {'t_end':>8s} "
          f"{'Y_solid':>9s} {'inter/char':>11s}  verdict")
    for T in targets:
        d = ROOT / "runs" / f"sampling_gpuT{T}"
        if not d.exists():
            print(f"{T:>6s} {'(no directory)':<34s} {'-':>8s} {'-':>9s} "
                  f"{'-':>11s}  MISSING")
            continue
        try:
            st = solid_state(d, f"ax688_gpu_T{T}")
        except WrongLeg as e:
            print(f"{T:>6s} {str(e).splitlines()[0]:<34s} {'-':>8s} {'-':>9s} "
                  f"{'-':>11s}  WRONG LEG -- refused")
            continue
        t, _ = read_series(d, "wood_S_global_integral")
        done = st["inter_over_char"] < 0.05
        print(f"{T:>6s} {'ax688_gpu_T' + T:<34s} {t[-1]:8.0f} {st['Ys']:9.5f} "
              f"{st['inter_over_char']:11.4f}  "
              f"{'complete' if done else 'STILL REACTING'}")
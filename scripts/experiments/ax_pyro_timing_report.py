"""ax_pyro_timing_report.py -- compute-time ledger of a solver run, from its log.

Why this exists instead of quoting the runner's own MLUPS line: for the
axisymmetric format the runner computes

    MLUPS = lb.nx * lb.ny * lb.nz * steps / wall

but ``LBM_ax`` sets ``nx = nr``, ``ny = nz`` (axial) **and** ``nz = nz``
(src/LBM/LBM_ax/_core.py: ``self.nr = int(Lx/dx)+1; self.nz = nz;
self.nx = self.nr; self.ny = self.nz``), i.e. the axial extent is counted
TWICE.  The sampling CSV header shows it verbatim -- ``nx=33, ny=96, nz=96``
for a 33x96 axisymmetric grid.  So the reported MLUPS is inflated by a factor
of nz (96x on this case) and must not be quoted as a throughput number.

This script therefore measures throughput from the wall-clock deltas the runner
prints at every ``outputControl.log.interval`` and divides by the TRUE cell
count, taken from the checkpoint / sampling header rather than from the
suspect expression.

Usage
-----
    python scripts/experiments/ax_pyro_timing_report.py \
        --log _tmp/ax_pyro_ramp60.log [--sampling sampling_ax_pyro_ramp60]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np

STEP_RE = re.compile(r"t\(LU\)=(\d+)")
TIME_RE = re.compile(r"Execution time:([0-9.]+)s, Total:([0-9.]+)s")
JIT_RE = re.compile(r"JIT compilation:([0-9.]+)s, Total:([0-9.]+)s")
GRID_RE = re.compile(r"Grid: nr=(\d+), nz=(\d+), dx=([0-9.eE+-]+)")
DESC_RE = re.compile(r"Axisymmetric grid: nr=(\d+), nz=(\d+)")
HEAD_RE = re.compile(r"nx=(\d+), ny=(\d+), nz=(\d+)")


def read_text(path: Path) -> str:
    """Decode a runner log written by either shell.

    PowerShell 5.1 redirection (``*> file`` / ``Tee-Object``) emits UTF-16LE with
    a BOM; a plain ``> file`` or a Git-Bash tee emits UTF-8.  Sniff the BOM and
    fall back to a BOM-less UTF-16 / UTF-8 decode so the instrument does not
    silently return zero rows on a log it simply cannot read.
    """
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    if raw[:3] == b"\xef\xbb\xbf":
        return raw.decode("utf-8-sig")
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-16")


def parse(log: Path):
    """Pair the step marks with the wall-clock marks.

    The runner emits them as two separate log lines per cadence --
    ``log.info(f"Execution time:...")`` then ``log.info(lb.log_info())`` -- so a
    single-line regex finds nothing.  A time mark describes the interval that
    ENDS at the step mark printed on the next line, so pair them in that order.
    Index-zipping is wrong: the JIT interval prints the timing line with a
    ``JIT compilation:`` prefix instead of the plain one, which shifts the two
    streams by one (that is exactly what produced d_step = 10000 / d_time = 0
    on the first version of this instrument).
    """
    pairs: list[tuple[float, float, float]] = []
    pending: tuple[float, float] | None = None
    jit_s = None
    nr = nz = None
    unpaired = 0
    for line in read_text(log).splitlines():
        m = GRID_RE.search(line)
        if m:
            nr, nz = int(m.group(1)), int(m.group(2))
        m = STEP_RE.search(line)
        if m:
            if pending is None:
                unpaired += 1
            else:
                pairs.append((float(m.group(1)), pending[0], pending[1]))
                pending = None
            continue
        m = JIT_RE.search(line)
        if m:
            jit_s = float(m.group(1))
            continue
        m = TIME_RE.search(line)
        if m:
            pending = (float(m.group(1)), float(m.group(2)))
    if unpaired:
        print(f"WARNING: {unpaired} step mark(s) with no preceding time mark "
              f"(the run's last step, normally) -- dropped")
    steps = [p[0] for p in pairs]
    exec_s = [p[1] for p in pairs]
    total_s = [p[2] for p in pairs]
    return steps, exec_s, total_s, jit_s, nr, nz


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", required=True, type=Path)
    ap.add_argument("--sampling", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    steps, exec_s, total_s, jit_s, nr, nz = parse(args.log)
    if not steps:
        raise SystemExit(f"no 'Execution time' lines in {args.log}")
    if nr is None:
        raise SystemExit("no 'Grid: nr=.., nz=..' line -- cannot size the grid")

    cells = nr * nz
    d_step = np.diff(steps)
    # ``Execution time`` is PER INTERVAL, not cumulative -- the runner resets
    # ``pre_time`` at every log line (``cal_t = time.time() - pre_time``).
    # Differencing it again would read jitter around 0.01 s as the interval and
    # produce a 10000 steps/s "throughput"; the interval time IS the mark.
    d_time = np.asarray(exec_s)[1:]
    ok = (d_step > 0) & (d_time > 0)
    dropped = int((~ok).sum())
    if dropped:
        print(f"WARNING: dropped {dropped} interval(s) with non-positive "
              f"step or time delta")
    d_step, d_time = d_step[ok], d_time[ok]
    steps_per_s = d_step / d_time
    mlups_true = steps_per_s * cells / 1e6
    total_steps = steps[-1]
    # Interval 0 spans the JIT (its timing line is printed with the
    # "JIT compilation:" prefix, so the step mark right after it is two print
    # intervals ahead).  Including it would flatter the median; report the JIT
    # separately and keep the steady-state statistics on the rest.
    first_label = "first interval"
    if jit_s is not None and steps_per_s.size:
        steps_per_s = steps_per_s[1:]
        mlups_true = mlups_true[1:]
        first_label = "first steady interval"
    # the runner's own factor: it charges nz twice (nx=nr, ny=nz, nz=nz)
    reported_factor = float(nz)
    mlups_reported = float(np.median(mlups_true)) * reported_factor

    lines = [
        "ax pyrolysis -- compute-time ledger",
        f"source log          : {args.log.name}",
        f"grid                : nr={nr} nz={nz} -> {cells} true cells "
        f"(dr = dz, one DX)",
        f"logged steps        : {total_steps}",
        f"JIT (first interval): {jit_s:.2f} s" if jit_s else "JIT: not recorded",
        "",
        f"{'stat':<22s} {'steps/s':>12s} {'true MLUPS':>12s}",
        f"{first_label:<22s} {steps_per_s[0]:12.1f} {mlups_true[0]:12.4f}",
        f"{'median':<22s} {np.median(steps_per_s):12.1f} "
        f"{np.median(mlups_true):12.4f}",
        f"{'mean':<22s} {np.mean(steps_per_s):12.1f} {np.mean(mlups_true):12.4f}",
        f"{'last interval':<22s} {steps_per_s[-1]:12.1f} {mlups_true[-1]:12.4f}",
        "",
        f"stepping wall time  : {total_s[-1]:.2f} s (runner 'Total' at the last log line)",
        f"JIT share           : {(jit_s or 0.0) / max(total_s[-1], 1e-9) * 100:.1f} %",
        "",
        "MLUPS bookkeeping check",
        f"  runner expression : lb.nx*lb.ny*lb.nz = {nr}*{nz}*{nz} = "
        f"{nr * nz * nz} (axial extent charged twice)",
        f"  true cell count   : {cells}",
        f"  inflation factor  : x{nz:g}",
        f"  reported MLUPS    : ~{mlups_reported:.2f}  <- do not quote",
        f"  true MLUPS        : ~{np.median(mlups_true):.4f}",
    ]
    if args.sampling:
        for csv in sorted(args.sampling.glob("*.csv")):
            head = csv.read_text(encoding="utf-8", errors="replace").splitlines()[0]
            m = HEAD_RE.search(head)
            if m:
                lines.append(f"  sampling header    : nx={m.group(1)} ny={m.group(2)} "
                             f"nz={m.group(3)}  (confirms the double count)")
                break
    text = "\n".join(lines)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

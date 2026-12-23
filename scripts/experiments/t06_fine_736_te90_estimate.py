"""Read-only t_e90 check for t06_fine_736 from archived sampling CSVs.

Role: post-analysis of runs/t06_2026-12-02/t06_fine_736 (dx=0.5 mm, 736 K).
summary.json reports t_e90=null at t_last=650 s. This script reconstructs
X(t) = 1 - (wood+intermediate+char)/m0 directly from the sampling CSVs and
checks whether 0.90 is ever attained. Conclusion from the archived data:
X plateaus at 0.772819 < 0.90 (terminal char ≈0.227*m0), so t_e90 is
UNREACHABLE under this chemistry — extending the leg does not help.
It NEVER writes into the run directory, never touches the GPU, never starts a solver.

t_e90 definition is taken verbatim from scripts/experiments/sup_analyze.py:
  m0   = wood_S_global_integral.csv value at t=0
  conv = [(t, 1 - (wood+intermediate+char)/m0)]
  t_e  = crossing(conv, level): first linear-interpolated crossing of `level`.

crossing() is linear interpolation between adjacent samples; if conv is not
monotone it takes the first adjacent pair whose endpoints straddle the level.

Usage (from repo root):
  python scripts/experiments/t06_fine_736_te90_estimate.py \
      [runs/t06_2026-12-02/t06_fine_736]

Prints the X(t) tail and the verdict (max X, plateau detection). Linear
extrapolation of the recent slope is shown ONLY to quantify how far 0.90 is:
it is a non-physical upper-bound illustration, not a prediction.
"""
import csv
import pathlib
import sys


def read_series(path: pathlib.Path):
    """Return (column_name, [(t, value), ...]); skip '#' comment lines (R08)."""
    with open(path, encoding="utf-8") as fh:
        rows = [r for r in csv.reader(fh) if r and not r[0].startswith("#")]
    head = rows[0]
    data = [(float(r[0]), float(r[1])) for r in rows[1:] if len(r) >= 2]
    return head[1], data


def crossing(series, level):
    """Same definition as sup_analyze.py::crossing (linear interpolation)."""
    for (t0, v0), (t1, v1) in zip(series, series[1:]):
        if (v0 - level) * (v1 - level) <= 0 and v0 != v1:
            return t0 + (level - v0) * (t1 - t0) / (v1 - v0)
    return None


def main(argv):
    run_dir = pathlib.Path(argv[0]) if argv else pathlib.Path("runs/t06_2026-12-02/t06_fine_736")
    names = ("wood", "intermediate", "char")
    series = {}
    for n in names:
        _, series[n] = read_series(run_dir / f"{n}_S_global_integral.csv")
    wood = series["wood"]
    m0 = wood[0][1]
    n = min(len(series[n]) for n in names)
    times = [wood[i][0] for i in range(n)]
    conv = [(times[i], 1.0 - sum(series[k][i][1] for k in names) / m0) for i in range(n)]

    print(f"run_dir={run_dir}  m0={m0:.10g}  samples={n}  t_last={times[-1]:.1f} s")
    print(f"t_e90 in summary.json (at 650 s): null;  X(650)={conv[-1][1]:.6f}")
    print("\nX(t) tail (every 50 s from 400 s):")
    for t, x in conv:
        if t >= 400 and abs(t / 50 - round(t / 50)) < 1e-9:
            print(f"  t={t:7.1f} s  X={x:.6f}")

    exact = crossing(conv, 0.90)
    x_max = max(x for _, x in conv)
    print(f"\nmax X over all {n} samples = {x_max:.6f} (< 0.90? {x_max < 0.90})")
    print(f"Direct crossing(conv, 0.90) on archived data: {exact}")
    if exact is None and x_max < 0.90:
        print("VERDICT: t_e90 is UNREACHABLE under this chemistry -- X plateaus at "
              f"{x_max:.6f} (stable product char). No continuation run can produce t_e90.")

    # Recent slope: last 150 s of X(t), least-squares (linear extrapolation
    # of the slow recent rate). The last 50 s increment is also reported.
    tail = [c for c in conv if c[0] >= times[-1] - 150]
    if len(tail) >= 2:
        ts = [t for t, _ in tail]
        xs = [x for _, x in tail]
        mt = sum(ts) / len(ts)
        mx = sum(xs) / len(xs)
        den = sum((t - mt) ** 2 for t in ts)
        slope = sum((t - mt) * (x - mx) for t, x in zip(ts, xs)) / den if den else 0.0
        last50 = (conv[-1][1] - next(x for t, x in reversed(conv) if t <= times[-1] - 50)) / 50.0
        print(f"\nRecent 150 s LS slope dX/dt = {slope:.6e} 1/s")
        print(f"Last-50 s average dX/dt  = {last50:.6e} 1/s")
        for label, rate in (("LS-150s", slope), ("last-50s", last50)):
            if rate > 0:
                t_hat = times[-1] + (0.90 - conv[-1][1]) / rate
                print(f"  linear extrapolation ({label}): t_e90 approx {t_hat:.1f} s "
                      f"(+{t_hat - times[-1]:.1f} s beyond archived end)")
    print("\nNOTE: the extrapolations above assume the recent slope persists. With X<0.90")
    print("and a vanishing slope they are only a NON-PHYSICAL illustration of how far")
    print("0.90 is; they are NOT t_e90 estimates and must not be quoted as such.")


if __name__ == "__main__":
    main(sys.argv[1:])

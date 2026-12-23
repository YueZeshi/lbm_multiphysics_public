"""Compare a wood-sphere LBM leg against the experimental reference.

**What the reference is** (corrected, per the user): the four series
in `docs/comsol/pyrolysis_wood_experimental_data_*.txt` are **experimental
measurements** — the Park et al. 2010 wood-sphere pyrolysis experiment (the
COMSOL demo's slides say the parameter estimation is done *against* this
experimental data).  We hold **no COMSOL simulation output**, so this is an
LBM-vs-experiment comparison, not LBM-vs-COMSOL.  The remaining files in
`docs/comsol/` are the COMSOL *model definition* (reaction scheme, properties,
boundary conditions) and are used to define the case, not as a data source.

Reference series (t in [0, 615] s):
  pyrolysis_wood_experimental_data_T_center.txt    t ;T  (59 pts)
  pyrolysis_wood_experimental_data_T_middle.txt    (53 pts)
  pyrolysis_wood_experimental_data_T_surface.txt   (60 pts)
  pyrolysis_wood_experimental_data_Y.txt           (68 pts)

LBM leg (runner sampling output directory, e.g.
data/benchmark/wood_sphere_legs/<leg>/sampling):
  TS_center_point.csv / TS_middle_point.csv / TS_surface_point.csv
  wood_S_global_integral.csv / intermediate_S_global_integral.csv /
  char_S_global_integral.csv        -> Y(t) = (wood+inter+char)/m0, m0 = wood(0)

Metrics per series: RMSE, MAE, median AE, mean signed bias and max |error|,
plus crossing anchors (first time Y falls below 0.9 / 0.5) and the
end-of-window value.  A machine-readable metrics.json and a 4-panel comparison
PNG are written next to the leg.

The module also exposes compute_metrics()/make_figure() as a library for
scripts/experiments/wood_sphere_calib_sweep.py.

Usage (repo venv, from the repo root):
    .venv/Scripts/python.exe scripts/experiments/wood_sphere_calib_compare.py \
        --leg data/benchmark/wood_sphere_legs/baseline
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REF_DIR = os.path.join(ROOT, "docs", "comsol")

SERIES = [
    # (key, ref file, LBM csv stem in the sampling dir, label, unit)
    ("T_center", "pyrolysis_wood_experimental_data_T_center.txt",
     "TS_center_point.csv", "T center", "K"),
    ("T_middle", "pyrolysis_wood_experimental_data_T_middle.txt",
     "TS_middle_point.csv", "T middle (r=R/2)", "K"),
    ("T_surface", "pyrolysis_wood_experimental_data_T_surface.txt",
     "TS_surface_point.csv", "T surface", "K"),
]
Y_REF = "pyrolysis_wood_experimental_data_Y.txt"


def read_ref(name):
    t, v = [], []
    with open(os.path.join(REF_DIR, name), encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            a, b = line.split(";")
            t.append(float(a))
            v.append(float(b))
    return np.asarray(t), np.asarray(v)


def read_csv(path):
    """Runner sampling CSV: leading '#' comment rows, header, t in col 0."""
    rows = []
    with open(path, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 2 or parts[0].startswith("t "):
                continue
            try:
                rows.append([float(x) for x in parts])
            except ValueError:
                continue
    return np.asarray(rows)


def crossing(t, y, level):
    """First downward crossing of `level` (linear interpolation)."""
    for k in range(1, len(t)):
        if y[k - 1] >= level > y[k]:
            return t[k - 1] + (y[k - 1] - level) / (y[k - 1] - y[k]) * (t[k] - t[k - 1])
    return float("nan")


def leg_y(samp):
    """Y(t) = (wood + intermediate + char) / m0 from the global integrals."""
    wood = read_csv(os.path.join(samp, "wood_S_global_integral.csv"))
    inter = read_csv(os.path.join(samp, "intermediate_S_global_integral.csv"))
    char = read_csv(os.path.join(samp, "char_S_global_integral.csv"))
    m0 = wood[0, 1]
    t = wood[:, 0]

    def on_grid(arr):
        return np.interp(t, arr[:, 0], arr[:, 1])

    return t, (on_grid(wood) + on_grid(inter) + on_grid(char)) / m0


def series_stats(t_lbm, v_lbm, t_ref, v_ref):
    v_on_ref = np.interp(t_ref, t_lbm, v_lbm)
    err = v_on_ref - v_ref
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "medae": float(np.median(np.abs(err))),
        "bias": float(np.mean(err)),
        "max_abs": float(np.max(np.abs(err))),
        "n_ref": int(len(t_ref)),
    }


def compute_metrics(samp):
    """Series + anchor metrics for one leg's sampling directory."""
    metrics = {"series": {}}
    for key, ref_file, csv_name, _label, _unit in SERIES:
        t_ref, v_ref = read_ref(ref_file)
        arr = read_csv(os.path.join(samp, csv_name))
        metrics["series"][key] = series_stats(arr[:, 0], arr[:, 1], t_ref, v_ref)
    t_ref, v_ref = read_ref(Y_REF)
    t_lbm, y_lbm = leg_y(samp)
    metrics["series"]["Y"] = series_stats(t_lbm, y_lbm, t_ref, v_ref)
    tsc = read_csv(os.path.join(samp, "TS_center_point.csv"))
    metrics["anchors"] = {
        "t_Y_0.9_ref": crossing(t_ref, v_ref, 0.9),
        "t_Y_0.5_ref": crossing(t_ref, v_ref, 0.5),
        "t_Y_0.9_lbm": crossing(t_lbm, y_lbm, 0.9),
        "t_Y_0.5_lbm": crossing(t_lbm, y_lbm, 0.5),
        "Y_end_ref": float(v_ref[-1]),
        "Y_end_lbm": float(y_lbm[-1]),
        "T_center_peak_ref": float(np.max(read_ref(SERIES[0][1])[1])),
        "T_center_peak_lbm": float(np.max(tsc[:, 1])),
    }
    return metrics


def make_figure(samp, png, metrics, title):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for ax, (key, ref_file, csv_name, label, unit) in zip(axes.ravel(), SERIES):
        t_ref, v_ref = read_ref(ref_file)
        arr = read_csv(os.path.join(samp, csv_name))
        ax.plot(t_ref, v_ref, "k-o", ms=3, lw=1.2, label="experiment (Park 2010)")
        ax.plot(arr[:, 0], arr[:, 1], "r-", lw=1.2, label="LBM")
        st = metrics["series"][key]
        ax.set_title("%s  RMSE=%.1f %s, bias=%+.1f"
                     % (label, st["rmse"], unit, st["bias"]), fontsize=9)
        ax.set_xlabel("t (s)")
        ax.set_ylabel("%s (%s)" % (label, unit))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    ax = axes[1, 1]
    t_ref, v_ref = read_ref(Y_REF)
    t_lbm, y_lbm = leg_y(samp)
    ax.plot(t_ref, v_ref, "k-o", ms=3, lw=1.2, label="experiment (Park 2010)")
    ax.plot(t_lbm, y_lbm, "r-", lw=1.2, label="LBM")
    st = metrics["series"]["Y"]
    ax.set_title("Y = m_solid/m0   RMSE=%.3f, bias=%+.3f" % (st["rmse"], st["bias"]),
                 fontsize=9)
    ax.set_xlabel("t (s)")
    ax.set_ylabel("Y (-)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(png, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", required=True,
                    help="leg directory containing the sampling/ output")
    ap.add_argument("--sampling", default=None,
                    help="explicit sampling directory (default <leg>/sampling)")
    ap.add_argument("--out", default=None, help="output directory (default <leg>)")
    args = ap.parse_args()
    samp = args.sampling or os.path.join(args.leg, "sampling")
    out = args.out or args.leg
    os.makedirs(out, exist_ok=True)

    metrics = {"leg": os.path.basename(os.path.abspath(args.leg))}
    metrics.update(compute_metrics(samp))
    make_figure(samp, os.path.join(out, "compare.png"), metrics,
                "wood sphere: %s vs experiment (Park 2010)" % metrics["leg"])
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    print("LEG %s" % metrics["leg"])
    print("%-10s %9s %9s %9s %9s %9s"
          % ("series", "RMSE", "MAE", "MedAE", "bias", "max|e|"))
    for key, st in metrics["series"].items():
        print("%-10s %9.3f %9.3f %9.3f %9.3f %9.3f"
              % (key, st["rmse"], st["mae"], st["medae"], st["bias"], st["max_abs"]))
    a = metrics["anchors"]
    print("anchors: t(Y=0.9) ref %.1f / lbm %.1f s | t(Y=0.5) ref %.1f / lbm %.1f s"
          % (a["t_Y_0.9_ref"], a["t_Y_0.9_lbm"], a["t_Y_0.5_ref"], a["t_Y_0.5_lbm"]))
    print("         Y_end ref %.3f / lbm %.3f | T_center_peak ref %.1f / lbm %.1f K"
          % (a["Y_end_ref"], a["Y_end_lbm"], a["T_center_peak_ref"], a["T_center_peak_lbm"]))
    print("wrote %s" % os.path.join(out, "compare.png"))


if __name__ == "__main__":
    main()

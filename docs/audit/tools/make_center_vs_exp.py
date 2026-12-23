
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "D:/YZS/lbm_multiphysics/docs/audit/data/"
F = "D:/YZS/lbm_multiphysics/docs/audit/figures/"

def model(name):
    t, tc, ts = [], [], []
    with open(D + "center_T_" + name + ".csv", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            t.append(float(row["time"]))
            tc.append(float(row["Tc"]))
            ts.append(float(row["Tsurf"]))
    return t, tc, ts

def exp(fn):
    rows = []
    with open(D + fn, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            p = line.split()
            if len(p) < 3:
                continue
            try:
                rows.append((float(p[0]), float(p[1]), float(p[2])))
            except ValueError:
                continue
    return rows

def errs(fn):
    t, e = [], []
    if not os.path.exists(D + fn):
        return t, e
    with open(D + fn, encoding="utf-8") as f:
        for line in f:
            line = line.split("#")[0].strip()
            if not line:
                continue
            p = line.split()
            if len(p) < 3:
                continue
            try:
                t.append(float(p[0])); e.append(float(p[-1]))
            except ValueError:
                continue
    return t, e

panels = [
    (633, 638, "T633", "exp_T_638.dat", "exp_Terr_638.dat", "633 K model / 638 K exp"),
    (688, 688, "T688", "exp_T_688.dat", "exp_Terr_688.dat", "688 K"),
    (879, 879, "T879", "exp_T_879.dat", "exp_Terr_879.dat", "879 K"),
]

fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), sharey=True)
for ax, (Tm, Te, name, efn, tfn, title) in zip(axes, panels):
    t, tc, ts = model(name)
    rows = exp(efn)
    et = [r[0] for r in rows]
    es = [r[1] for r in rows]
    ec = [r[2] for r in rows]
    ax.axhline(Tm, color="0.55", ls=":", lw=1.2, label="furnace %d K" % Tm)
    ax.plot(t, tc, color="#c0392b", lw=2.2, label="model, centre (gas)")
    ax.plot(t, ts, color="#e67e22", lw=1.8, ls="--", label="model, pellet surface")
    ax.plot(et, ec, color="#1f4e79", lw=1.2, marker="o", ms=3.4, mfc="none", label="exp, centre")
    ax.plot(et, es, color="#2e8b57", lw=1.0, marker="s", ms=3.0, mfc="none", label="exp, surface")
    ax.set_xlabel("time (s)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, 820)
axes[0].set_ylabel("temperature (K)")
axes[0].set_ylim(280, 900)
axes[0].legend(loc="lower right", fontsize=8.5, framealpha=0.9)
fig.suptitle("Pellet centre / surface temperature: model (v2606 upstream) vs Park experiment", fontsize=13)
fig.tight_layout(rect=[0, 0, 1, 0.94])
fig.savefig(F + "fig_center_T_vs_exp.png", dpi=140, bbox_inches="tight")
print("saved fig_center_T_vs_exp.png")

# quantitative comparison table
def interp(xs, ys, x):
    for i in range(len(xs) - 1):
        if xs[i] <= x <= xs[i + 1]:
            w = (x - xs[i]) / (xs[i + 1] - xs[i]) if xs[i + 1] > xs[i] else 0.0
            return ys[i] + w * (ys[i + 1] - ys[i])
    return None

print("T_furn  t   model_Tc  exp_Tc  diff")
for Tm, Te, name, efn, tfn, title in panels:
    t, tc, ts = model(name)
    rows = exp(efn)
    et = [r[0] for r in rows]; ec = [r[2] for r in rows]
    for probe in (100, 200, 300, 400, 500, 600, 700, 800):
        if probe > t[-1] or probe > et[-1]:
            continue
        mc = interp(t, tc, probe); ecv = interp(et, ec, probe)
        if mc is None or ecv is None:
            continue
        print("%5d %4d  %8.1f %8.1f %+8.1f" % (Te, probe, mc, ecv, mc - ecv))
    print("  model peak Tc = %.1f @ %.1f s ; exp peak Tc = %.1f @ %.1f s"
          % (max(tc), t[tc.index(max(tc))], max(ec), et[ec.index(max(ec))]))

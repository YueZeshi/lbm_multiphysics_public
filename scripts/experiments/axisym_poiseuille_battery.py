"""Battery driver for the axisymmetric-LBM Poiseuille prototype.

Runs the validation matrix of
``scripts/experiments/axisym_poiseuille_numpy.py`` (both schemes x cases x
refinement x forcing controls), saves profiles/figures to
``output_axisym_numpy/`` and prints the summary tables used in
````.

Usage:
    python scripts/experiments/axisym_poiseuille_battery.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import axisym_poiseuille_numpy as proto
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = proto.REPO / "output_axisym_numpy"


def run(tag, **kw):
    # The host commit charge spikes when other heavy jobs run concurrently;
    # a transient MemoryError here is environmental, so retry a few times.
    res = None
    for attempt in range(5):
        try:
            res = proto.run_case(**kw)
            break
        except MemoryError:
            import gc
            import time

            gc.collect()
            time.sleep(30)
    np.savetxt(
        OUT / f"profile_{tag}.csv",
        np.column_stack([res["r"], res["profile_num"], res["profile_ana"]]),
        header="r,u_numeric,u_analytic",
        comments="",
        delimiter=",",
    )
    np.savetxt(
        OUT / f"convergence_{tag}.csv",
        np.array(res["umax_hist"]),
        header="step,umax",
        comments="",
        delimiter=",",
    )
    print(
        f"  {tag:24s} umax={res['umax_num']:.10f} rel_err={res['vmax_rel_err']:+.3e} "
        f"R_eff={res['R_eff']:.4f} nu_eff={res['nu_eff']:.6f} R2={res['r2']:.10f} "
        f"mass={res['mass_drift']:.1e} steps={res['steps_run']}"
    )
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}

    print("== 1. repo-aligned case (nr=40, nu=0.2, g=2e-5) ==")
    for scheme in ("reis", "zhou"):
        results[f"repo_{scheme}"] = run(
            f"repo_{scheme}", scheme=scheme, nr=40, nz=20, nu=0.2, g=2e-5, steps=50_000
        )

    print("== 2. paper-scaled case (nr=64, nu=0.1, umax target 0.05) ==")
    for scheme in ("reis", "zhou"):
        results[f"paper_{scheme}"] = run(
            f"paper_{scheme}",
            scheme=scheme,
            nr=64,
            nz=64,
            nu=0.1,
            g=4.8828125e-06,
            steps=50_000,
        )

    print("== 3. spatial refinement (error should fall ~ O(dr^2)) ==")
    refine = {}
    for nr in (20, 40, 80):
        for scheme in ("reis", "zhou"):
            key = f"refine{nr}_{scheme}"
            refine[key] = run(
                key,
                scheme=scheme,
                nr=nr,
                nz=max(8, nr // 2),
                nu=0.2,
                g=2e-5,
                steps=50_000,
            )
            results[key] = refine[key]

    print("== 4. forcing controls (zhou direct literal format) ==")
    results["repo_zhou_direct"] = run(
        "repo_zhou_direct",
        scheme="zhou",
        nr=40,
        nz=20,
        nu=0.2,
        g=2e-5,
        steps=50_000,
        forcing="direct",
    )

    # ---- figures ----
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    for ax, case in zip(axes, ("repo", "paper")):
        for scheme, color in (("reis", "tab:blue"), ("zhou", "tab:red")):
            res = results[f"{case}_{scheme}"]
            ax.plot(
                res["r"] / res["R"],
                res["profile_num"],
                "o",
                ms=3.5,
                color=color,
                label=f"{scheme} (num)",
            )
        res = results[f"{case}_zhou"]
        rr = np.linspace(0, 1, 100)
        ax.plot(
            rr,
            res["umax_ana"] * (1 - rr**2),
            "k-",
            lw=1.2,
            label="analytic",
        )
        ax.set_xlabel("r / R")
        ax.set_ylabel("u_x")
        ax.set_title(
            f"{case}: nr={res['nr']}, nu={res['nu']}, "
            f"umax err reis={results[f'{case}_reis']['vmax_rel_err']:+.1e}, "
            f"zhou={results[f'{case}_zhou']['vmax_rel_err']:+.1e}"
        )
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "profiles.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=130)
    nrs = np.array([20, 40, 80])
    for scheme, color in (("reis", "tab:blue"), ("zhou", "tab:red")):
        err = [
            abs(refine[f"refine{nr}_{scheme}"]["vmax_rel_err"]) for nr in nrs
        ]
        ax.loglog(nrs, err, "o-", color=color, label=f"{scheme} |umax rel err|")
    ref = err[0] * (nrs[0] / nrs) ** 2
    ax.loglog(nrs, ref, "k--", lw=1, label="O(nr$^{-2}$)")
    ax.set_xlabel("nr (radial cells)")
    ax.set_ylabel("|umax relative error|")
    ax.set_title("Spatial refinement (nu=0.2, g=2e-5)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "refinement.png")

    fig, ax = plt.subplots(figsize=(5.2, 4.0), dpi=130)
    for scheme, color in (("reis", "tab:blue"), ("zhou", "tab:red")):
        hist = np.array(results[f"repo_{scheme}"]["umax_hist"])
        ax.semilogx(
            hist[:, 0] + 1, hist[:, 1] / results[f"repo_{scheme}"]["umax_ana"],
            "-", color=color, label=f"{scheme} umax/umax_ana",
        )
    ax.axhline(1.0, color="k", lw=1, ls="--")
    ax.set_xlabel("step")
    ax.set_ylabel("umax / umax_analytic")
    ax.set_title("Convergence (repo case)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "convergence.png")

    summary = {
        k: {kk: vv for kk, vv in v.items() if not isinstance(vv, (np.ndarray, list))}
        for k, v in results.items()
    }
    (OUT / "battery_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"figures + battery_summary.json -> {OUT}")


if __name__ == "__main__":
    main()

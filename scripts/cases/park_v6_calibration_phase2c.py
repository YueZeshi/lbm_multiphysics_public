#!/usr/bin/env python3
"""Phase 2c: Grid optimization for Park calibration v6.

Directly minimize RMSE across all 6 Park TGA temperatures by adjusting
A factors of the 6-step mechanism. Uses analytical ODE solver.

Key insight: TGA Char yield is dominated by solid residue (Interm+Char).
The secondary Tar cracking determines thick particle yields.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
import numpy as np

PARK_TGA = {
    633: {"char": 0.31, "tar": 0.47, "gas": 0.22},
    683: {"char": 0.27, "tar": 0.49, "gas": 0.24},
    736: {"char": 0.24, "tar": 0.49, "gas": 0.27},
    783: {"char": 0.21, "tar": 0.46, "gas": 0.33},
    831: {"char": 0.19, "tar": 0.41, "gas": 0.40},
    879: {"char": 0.17, "tar": 0.35, "gas": 0.48},
}

PARK_THICK = {
    736: {"char": 0.28, "tar": 0.38, "gas": 0.34},
    783: {"char": 0.25, "tar": 0.32, "gas": 0.43},
    879: {"char": 0.22, "tar": 0.22, "gas": 0.56},
}

def single_k(A, Ea, b, T):
    return A * (T ** b) * np.exp(-Ea / (8.314 * T))


def compute_yields(rxns, T, t_end, dt=0.001):
    """Analytical ODE integration with adaptive dt."""
    sp_names = ["Wood", "Interm", "Char", "Tar", "Syngas"]

    # Parse reactions: list of (reactant_name, A, Ea, b, products_dict)
    # products_dict: {prod_name: coef}
    parsed = []
    for r in rxns:
        reac, A, Ea, b, prods = r
        parsed.append({
            "reactant": reac,
            "reactant_idx": sp_names.index(reac),
            "A": A, "Ea": Ea, "b": b,
            "products": {n: c for n, c in prods.items()},
        })

    # Adaptive dt
    k_max = sum(single_k(r["A"], r["Ea"], r["b"], T) for r in parsed)
    local_dt = min(dt, 0.005 / max(k_max, 1e-30))
    steps = max(int(t_end / local_dt), 1)

    S = np.array([1.0, 0.0, 0.0, 0.0, 0.0])  # Wood, Int, Char, Tar, Gas

    for _ in range(steps):
        k_arr = np.array([single_k(r["A"], r["Ea"], r["b"], T) *
                          max(S[r["reactant_idx"]], 0.0) for r in parsed])

        k_cons = np.zeros(5)
        for i, r in enumerate(parsed):
            k_cons[r["reactant_idx"]] += k_arr[i]

        dS = np.zeros(5)

        for j in range(5):
            if S[j] > 1e-15 and k_cons[j] > 0:
                decay = 1.0 - np.exp(-k_cons[j] * local_dt)
                dS[j] -= S[j] * decay

        for i, r in enumerate(parsed):
            ri = r["reactant_idx"]
            if ri < 0 or k_arr[i] <= 0:
                continue
            if k_cons[ri] <= 0:
                continue
            frac = k_arr[i] / k_cons[ri]
            consumed = S[ri] * (1.0 - np.exp(-k_cons[ri] * local_dt))
            r_cons = consumed * frac
            tot_prod = sum(r["products"].values())
            if tot_prod > 0:
                for prod_name, coef in r["products"].items():
                    pj = sp_names.index(prod_name)
                    dS[pj] += r_cons * coef / tot_prod

        S = np.maximum(S + dS, 0.0)

    return {"Wood": S[0], "Interm": S[1], "Char": S[2], "Tar": S[3], "Gas": S[4]}


def rmse_single(y, exp):
    return np.sqrt((y["Char"] - exp["char"])**2 + (y["Tar"] - exp["tar"])**2 + (y["Gas"] - exp["gas"])**2)


def compute_rmse(rxns, data=PARK_TGA, t_end=5.0):
    total = 0.0
    for Tk in sorted(data.keys()):
        y = compute_yields(rxns, Tk, t_end)
        exp = data[Tk]
        total += rmse_single(y, exp)
    return total


def grid_optimize():
    """Grid search over A factors and R3 A factor."""
    print("=" * 76)
    print("Phase 2c: Grid Optimization — Minimize RMSE Across 6 Temperatures")
    print("=" * 76)
    print("Using t_end=5.0s (LBM-compatible timescale)")
    print("=" * 76)

    # Original Park Ea values
    # R1: Wood → Tar, Ea=148000
    # R2: Wood → Syngas, Ea=152700
    # R3: Wood → Interm, Ea=111700
    # R4: Interm → Char, Ea=161000
    # R5: Tar → Char, Ea=108000
    # R6: Tar → Syngas, Ea=108000

    # Scan A1 and A3 (primary), then A5 and A6 (secondary)
    # Fix A2 = A1 * (4.38e9/1.08e10) = A1 * 0.4056
    # Fix A4 = 1.38e10 (original)

    print("\n--- Grid 1: Primary A1 × R3_scale ---")
    print(f"{'A1_scale':>12} {'R3_scale':>10} {'Char_783':>10} {'Tar_783':>10} {'Gas_783':>10} "
          f"{'RMSE_TGA':>10}")
    print("-" * 65)

    results = []
    A1_scales = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01]
    R3_scales = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0]

    for A1_s in A1_scales:
        A1 = 1.08e10 * A1_s
        A2 = A1 * (4.38e9 / 1.08e10)
        for R3_s in R3_scales:
            A3 = 3.75e6 * R3_s
            A4 = 1.38e10

            # No secondary cracking (t_end=5s, short enough)
            rxns = [
                ("Wood", A1, 148000, 0.0, {"Tar": 1.0}),
                ("Wood", A2, 152700, 0.0, {"Syngas": 1.0}),
                ("Wood", A3, 111700, 0.0, {"Interm": 1.0}),
                ("Interm", A4, 161000, 0.0, {"Char": 1.0}),
            ]

            total_rmse = compute_rmse(rxns, PARK_TGA, 5.0)
            y783 = compute_yields(rxns, 783, 5.0)

            results.append((A1_s, R3_s, A1, A2, A3, total_rmse, y783))

            if A1_s in [0.1, 0.01] or R3_s in [5.0, 50.0]:
                print(f"{A1_s:12.4f} {R3_s:10.1f} {y783['Char']:10.4f} {y783['Tar']:10.4f} "
                      f"{y783['Gas']:10.4f} {total_rmse:10.4f}")

    # Best result
    best = min(results, key=lambda x: x[5])
    print(f"\nBest primary: A1_scale={best[0]:.4f}, R3_scale={best[1]:.1f}")
    print(f"A1={best[2]:.4e}, A2={best[3]:.4e}, A3={best[4]:.4e}, RMSE={best[5]:.4f}")
    yb = best[6]
    print(f"T=783K: Char={yb['Char']:.4f}, Tar={yb['Tar']:.4f}, Gas={yb['Gas']:.4f}")

    # Now scan secondary cracking params
    A1_best, A2_best, A3_best = best[2], best[3], best[4]
    A4 = 1.38e10

    print("\n--- Grid 2: Secondary Cracking A5 × A6 ---")
    print(f"{'A5_scale':>10} {'A6_scale':>10} {'Char':>10} {'Tar':>10} {'Gas':>10} "
          f"{'RMSE_TGA':>10}")
    print("-" * 65)

    A5_scales = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
    A6_scales = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]

    results2 = []
    for A5_s in A5_scales:
        A5 = 1.0e5 * A5_s
        for A6_s in A6_scales:
            A6 = 4.28e6 * A6_s

            rxns = [
                ("Wood", A1_best, 148000, 0.0, {"Tar": 1.0}),
                ("Wood", A2_best, 152700, 0.0, {"Syngas": 1.0}),
                ("Wood", A3_best, 111700, 0.0, {"Interm": 1.0}),
                ("Interm", A4, 161000, 0.0, {"Char": 1.0}),
                ("Tar", A5, 108000, 0.0, {"Char": 1.0}),
                ("Tar", A6, 108000, 0.0, {"Syngas": 1.0}),
            ]

            total_rmse = compute_rmse(rxns, PARK_TGA, 5.0)
            y783 = compute_yields(rxns, 783, 5.0)
            results2.append((A5_s, A6_s, A5, A6, total_rmse, y783))

            if A5_s in [0.01, 0.1, 1.0] and A6_s in [0.01, 0.1, 1.0]:
                print(f"{A5_s:10.4f} {A6_s:10.4f} {y783['Char']:10.4f} {y783['Tar']:10.4f} "
                      f"{y783['Gas']:10.4f} {total_rmse:10.4f}")

    best2 = min(results2, key=lambda x: x[4])
    print(f"\nBest secondary: A5_scale={best2[0]:.4f}, A6_scale={best2[1]:.4f}")
    print(f"A5={best2[2]:.4e}, A6={best2[3]:.4e}, RMSE={best2[4]:.4f}")
    yb2 = best2[5]
    print(f"T=783K: Char={yb2['Char']:.4f}, Tar={yb2['Tar']:.4f}, Gas={yb2['Gas']:.4f}")

    return best, best2


def full_evaluation(best, best2):
    """Print full temperature scan with best parameters."""
    A1_best, A2_best, A3_best = best[2], best[3], best[4]
    A4 = 1.38e10
    A5_best, A6_best = best2[2], best2[3]

    rxns = [
        ("Wood", A1_best, 148000, 0.0, {"Tar": 1.0}),
        ("Wood", A2_best, 152700, 0.0, {"Syngas": 1.0}),
        ("Wood", A3_best, 111700, 0.0, {"Interm": 1.0}),
        ("Interm", A4, 161000, 0.0, {"Char": 1.0}),
        ("Tar", A5_best, 108000, 0.0, {"Char": 1.0}),
        ("Tar", A6_best, 108000, 0.0, {"Syngas": 1.0}),
    ]

    print("\n" + "=" * 76)
    print("FULL TEMPERATURE SCAN — Best Parameters")
    print("=" * 76)
    print(f"A1={A1_best:.4e}, A2={A2_best:.4e}, A3={A3_best:.4e}")
    print(f"A4={A4:.4e}, A5={A5_best:.4e}, A6={A6_best:.4e}")
    print(f"{'T(K)':>6} {'Wood':>8} {'Int':>8} {'Char_S':>8} {'Tar_S':>8} {'Gas_S':>8} "
          f"{'Char_E':>8} {'Tar_E':>8} {'Gas_E':>8} {'RMSE':>8}")
    print("-" * 80)

    total_rmse = 0.0
    for Tk in sorted(PARK_TGA.keys()):
        t_end = 5.0 if Tk >= 683 else 10.0
        y = compute_yields(rxns, Tk, t_end)
        exp = PARK_TGA[Tk]
        r = rmse_single(y, exp)
        total_rmse += r
        print(f"{Tk:6d} {y['Wood']:8.4f} {y['Interm']:8.4f} {y['Char']:8.4f} "
              f"{y['Tar']:8.4f} {y['Gas']:8.4f} {exp['char']:8.3f} {exp['tar']:8.3f} "
              f"{exp['gas']:8.3f} {r:8.4f}")

    avg_rmse = total_rmse / len(PARK_TGA)
    print(f"\nTotal RMSE: {total_rmse:.4f}, Average RMSE: {avg_rmse:.4f}")

    # Check thick particle too
    print("\n--- Thick Particle Predictions ---")
    for Tk in sorted(PARK_THICK.keys()):
        t_end = 5.0
        y = compute_yields(rxns, Tk, t_end)
        exp = PARK_THICK[Tk]
        r = rmse_single(y, exp)
        print(f"T={Tk:3d}K: Char={y['Char']:.3f}(exp={exp['char']:.2f}) "
              f"Tar={y['Tar']:.3f}(exp={exp['tar']:.2f}) "
              f"Gas={y['Gas']:.3f}(exp={exp['gas']:.2f}) RMSE={r:.4f}")

    return rxns


def run_lbm_equivalent(rxns):
    """Print parameters in LBM add_reaction() format."""
    A1, A2, A3 = rxns[0][1], rxns[1][1], rxns[2][1]
    A4 = rxns[3][1]
    A5, A6 = rxns[4][1], rxns[5][1]

    print("\n\n" + "=" * 76)
    print("LBM Reaction Format (for add_reaction API)")
    print("=" * 76)
    print(f"s.add_reaction('Wood => Tar',     A={A1:.4e}, Ea=148000, b=0.0, Tmin=400, deltaH=+80000)")
    print(f"s.add_reaction('Wood => Syngas',   A={A2:.4e}, Ea=152700, b=0.0, Tmin=400, deltaH=+80000)")
    print(f"s.add_reaction('Wood => Interm',   A={A3:.4e}, Ea=111700, b=0.0, Tmin=400, deltaH=+80000)")
    print(f"s.add_reaction('Interm => Char',   A={A4:.4e}, Ea=161000, b=0.0, Tmin=400, deltaH=-300000)")
    print(f"s.add_reaction('Tar => Char',      A={A5:.4e}, Ea=108000, b=0.0, Tmin=400, deltaH=-42000)")
    print(f"s.add_reaction('Tar => Syngas',    A={A6:.4e}, Ea=108000, b=0.0, Tmin=400, deltaH=-42000)")

    print("\nComparison with Park original:")
    print(f"  R1: {A1:.4e} vs 1.0800e+10 (x{A1/1.08e10:.4f})")
    print(f"  R2: {A2:.4e} vs 4.3800e+09 (x{A2/4.38e9:.4f})")
    print(f"  R3: {A3:.4e} vs 3.7500e+06 (x{A3/3.75e6:.4f})")
    print(f"  R4: {A4:.4e} vs 1.3800e+10 (x{A4/1.38e10:.4f})")
    print(f"  R5: {A5:.4e} vs 1.0000e+05 (x{A5/1.0e5:.4f})")
    print(f"  R6: {A6:.4e} vs 4.2800e+06 (x{A6/4.28e6:.4f})")


if __name__ == "__main__":
    best, best2 = grid_optimize()
    rxns = full_evaluation(best, best2)
    run_lbm_equivalent(rxns)
    print("\nDone.")

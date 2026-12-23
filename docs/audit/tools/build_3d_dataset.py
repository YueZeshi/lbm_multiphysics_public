#!/usr/bin/env python3
"""Consolidate the OF8 full-3D macro-TGA reference into tidy per-level CSVs.

Output (under data/reference/park_macro_tga_of8/):
    of_3d_level<K>.csv      5 s grid (0 .. T_end): gas/solid centre/mid/surface
                            temperatures, normalised solid mass yields, mean
                            solid temperature

Sources (all already in the repo, no new downloads):
    data/reference/park_macro_tga/<K>K/of3d/mass_yields.csv
    data/reference/park_macro_tga/<K>K/of3d/temperature_probes_1s.csv

The 3D runs are porousGasificationFoam @ OpenFOAM 8 (full 360-deg O-grid
cylinder, 18132 cells, mpirun -np 4, m0 = 5.426059616e-3 kg).  Do NOT use
docs/audit/data/of_3d_level*.csv: those legacy exports fell back to a constant
solid density when rhos was absent and therefore report constant m_total_m0=1.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
REF = REPO / "data/reference/park_macro_tga"
OUT = REPO / "data/reference/park_macro_tga_of8"
LEVELS = [633, 688, 736, 783, 831, 879]

HEADER = (
    "time_s,T_gas_center_K,T_gas_mid_K,T_gas_surface_K,"
    "T_solid_center_K,T_solid_mid_K,T_solid_surface_K,"
    "m_total_m0,m_wood_m0,m_char1_m0,m_char_m0,m_gas_plus_tar_m0,Ts_avg_K\n"
)


def read_rows(path):
    """Read a '#' commented CSV; return (header list, list of dicts)."""
    header = None
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        if line.startswith("#"):
            if header is None and "time" in line:
                header = [h.strip() for h in line.lstrip("#").split("(")[0].split(",") if h.strip()]
            continue
        if header is None:
            header = [h.strip() for h in line.split(",")]
            continue
        rows.append(dict(zip(header, [x.strip() for x in line.split(",")])))
    if header is None:
        raise ValueError(f"no header in {path}")
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for K in LEVELS:
        d = REF / f"{K}K/of3d"
        mass = read_rows(d / "mass_yields.csv")
        temp = read_rows(d / "temperature_probes_1s.csv")
        t_by_s = {round(float(r["time_s"])): r for r in temp}
        m_by_s = {round(float(r["time_s"])): r for r in mass}

        times = sorted(m_by_s)
        assert times[0] == 5 and times[-1] == max(t_by_s), (K, times[0], times[-1])
        assert all(times[i + 1] - times[i] == 5 for i in range(len(times) - 1)), K
        assert all(t in t_by_s for t in times), K

        lines = [HEADER]
        # t = 0: initial solid mass = m0, all three solid fractions (1, 0, 0)
        t0 = t_by_s[0]
        lines.append(
            "0.00,{T_gas_center_K},{T_gas_mid_K},{T_gas_surface_K},"
            "{Ts_solid_center_K},{Ts_solid_mid_K},{Ts_solid_surface_K},"
            "1.000000,1.000000,0.000000,0.000000,0.000000,305.000\n".format(**t0)
        )
        for t in times:
            m, q = m_by_s[t], t_by_s[t]
            mt, mw, mc1, mch = (float(m[k]) for k in
                                ("m_total_m0", "m_wood_m0", "m_char1_m0", "m_char_m0"))
            assert abs(mt - (mw + mc1 + mch)) < 2e-5, (K, t, mt, mw + mc1 + mch)
            assert abs(float(m["m_gas_plus_tar_m0"]) - (1.0 - mt)) < 2e-5, (K, t, mt)
            lines.append(
                f"{t:.2f},{q['T_gas_center_K']},{q['T_gas_mid_K']},{q['T_gas_surface_K']},"
                f"{q['Ts_solid_center_K']},{q['Ts_solid_mid_K']},{q['Ts_solid_surface_K']},"
                f"{mt:.6f},{mw:.6f},{mc1:.6f},{mch:.6f},"
                f"{m['m_gas_plus_tar_m0']},{m['Ts_avg_K']}\n"
            )

        out = OUT / f"of_3d_level{K}.csv"
        out.write_text("".join(lines), encoding="utf-8")
        ax_last = (OUT / f"of_ax_level{K}.csv").read_text(encoding="utf-8").splitlines()[-1].split(",")
        ax_mfinal = float(ax_last[7])
        print(f"{K} K: {len(lines)-1} rows, t_end={times[-1]} s, "
              f"m_final_3d={mt:.6f}, m_final_ax={ax_mfinal:.6f}, "
              f"diff={abs(mt - ax_mfinal)/ax_mfinal*100:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Regenerate data/reference/park_macro_tga/<T>K/ofax/ from the 2026-10-21 upstream runs.

Source of truth: docs/audit/data/{center_T_<case>.csv, <name>_series.csv, <name>_log.csv}
plus the per-cell solid fields in the run directories (for wood/char1/char split).

Writes:
  mass_yields.csv             same schema as the old file (m_total/wood/char1/char, m0-normalised, Ts_avg)
  temperature_probes_1s.csv   same schema (6 probe columns, 1 s grid)
  meta.json                   provenance + new m0 + endTime
"""
import os, sys, json, csv
sys.path.insert(0, '/home/yzs/dev/an')
import ofstat

CASES = [(633, 'T633'), (688, 'T688'), (736, 'UP'),
         (783, 'T783'), (831, 'T831'), (879, 'T879')]
BASE = '/home/yzs/dev/benchmarks/v2606/'
REF = '/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga/'
DAT = '/mnt/d/YZS/lbm_multiphysics/docs/audit/data/'
RHOS = 1050.0

PROBE_IDS = None  # filled per case: 3 nearest cells to the old probe positions

def times(case):
    ts = []
    for d in os.listdir(case):
        try:
            v = float(d)
        except ValueError:
            continue
        if os.path.isdir(os.path.join(case, d)):
            ts.append((v, d))
    ts.sort()
    return ts

def nearest(g, pt):
    best, bd = None, 1e9
    for i, c in enumerate(g['C']):
        d = (c[0]-pt[0])**2 + (c[1]-pt[1])**2 + (c[2]-pt[2])**2
        if d < bd:
            bd, best = d, i
    return best

def main():
    for T, name in CASES:
        case = BASE + name
        g = ofstat.geometry(case)
        nC = g['nC']; V = g['V']
        eps0 = ofstat.scalar_list(ofstat.read_scalar(os.path.join(case, '0/porosityF0')), nC)
        pel = [i for i in range(nC) if eps0[i] < 0.5]

        # probe cells: same three locations the old dataset used
        pts = [(0.0004, 0.0, 1e-6), (0.00625, 0.0, 1e-6), (0.0122, 0.0, 1e-6)]
        pids = [nearest(g, p) for p in pts]

        ts = times(case)
        rows = []
        for t, d in ts:
            def rd(f):
                return ofstat.scalar_list(ofstat.read_scalar(os.path.join(case, d, f)), nC)
            eps = rd('porosityF')
            wood = rd('Ywood'); c1 = rd('Ychar1'); ch = rd('Ychar')
            Tgas = rd('T'); Ts = rd('Ts')
            solid = [(1.0-eps[i]) for i in range(nC)]
            m_w  = sum(RHOS*solid[i]*wood[i]*V[i] for i in pel)
            m_c1 = sum(RHOS*solid[i]*c1[i]*V[i]   for i in pel)
            m_ch = sum(RHOS*solid[i]*ch[i]*V[i]   for i in pel)
            m_tot = m_w + m_c1 + m_ch
            ts_avg = sum(Ts[i] for i in pel)/len(pel)
            rows.append(dict(t=t, m_w=m_w, m_c1=m_c1, m_ch=m_ch, m_tot=m_tot,
                             Ts_avg=ts_avg,
                             Tgc=Tgas[pids[0]], Tgm=Tgas[pids[1]], Tgs=Tgas[pids[2]],
                             Tsc=Ts[pids[0]],  Tsm=Ts[pids[1]],  Tss=Ts[pids[2]]))

        # m0 must be the GEOMETRIC initial solid mass: temperature-independent.
        # (Using rows[5]['m_tot'] was wrong: at high furnace T the pellet has
        #  already lost mass by t=5 s, so m0 drifted with temperature.)
        m0 = RHOS * sum((1.0-eps0[i])*V[i] for i in pel)
        outdir = os.path.join(REF, '%dK' % T, 'ofax')
        os.makedirs(outdir, exist_ok=True)

        with open(os.path.join(outdir, 'mass_yields.csv'), 'w', newline='', encoding='utf-8') as f:
            f.write('# time_s, m_total_kg, m_wood_kg, m_char1_kg, m_char_kg, '
                    'm_total_m0, m_wood_m0, m_char1_m0, m_char_m0, m_gas_plus_tar_m0, Ts_avg_K\n')
            f.write('# m0 = %.6e kg (geometric initial solid mass: 1050 * sum(1-eps0)*V over pellet cells; '
                    'temperature-independent)\n' % m0)
            f.write('# REGENERATED 2026-10-22 from upstream pjzuk/porousGasificationFoam @ a9da3e5 '
                    'on OpenFOAM-v2606 (run 2026-10-21). Old 2026-09 build superseded.\n')
            for r in rows:
                f.write('%g,%.6e,%.6e,%.6e,%.6e,%.6f,%.6f,%.6f,%.6f,%.6f,%.3f\n' % (
                    r['t'], r['m_tot'], r['m_w'], r['m_c1'], r['m_ch'],
                    r['m_tot']/m0, r['m_w']/m0, r['m_c1']/m0, r['m_ch']/m0,
                    1.0-r['m_tot']/m0, r['Ts_avg']))

        # 1 s grid via linear interpolation
        tt = [r['t'] for r in rows]
        def ip(key, x):
            if x <= tt[0]: return rows[0][key]
            if x >= tt[-1]: return rows[-1][key]
            lo, hi = 0, len(tt)-1
            while hi-lo > 1:
                mid = (lo+hi)//2
                if tt[mid] <= x: lo = mid
                else: hi = mid
            w = (x-tt[lo])/(tt[hi]-tt[lo])
            return rows[lo][key]*(1-w) + rows[hi][key]*w

        nend = int(rows[-1]['t'])
        with open(os.path.join(outdir, 'temperature_probes_1s.csv'), 'w', newline='', encoding='utf-8') as f:
            f.write('# time_s, T_gas_center_K, T_gas_mid_K, T_gas_surface_K, '
                    'Ts_solid_center_K, Ts_solid_mid_K, Ts_solid_surface_K\n')
            f.write("# probe positions: ['center (r~0.4mm)', 'mid (r=6.25mm)', 'near-surface (r=12.2mm)']\n")
            f.write('# REGENERATED 2026-10-22: linear interpolation of the 5 s output to a 1 s grid\n')
            for k in range(0, nend+1):
                f.write('%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.4f\n' % (
                    k, ip('Tgc',k), ip('Tgm',k), ip('Tgs',k),
                    ip('Tsc',k), ip('Tsm',k), ip('Tss',k)))

        meta = {
            "source": "ofax",
            "solver": "porousGasificationFoam (pjzuk/porousGasificationFoam @ a9da3e5, origin/main) "
                      "built against OpenFOAM-v2606",
            "solver_provenance": {
                "upstream_commit": "a9da3e5",
                "openfoam": "v2606 (ESI)",
                "binary_built_utc": "2026-10-21T03:57:04+08:00",
                "run_completed_utc": "2026-10-21",
                "supersedes": "2026-09-22 build with Srho-cache (R1) and RRg(i) (R2) regressions"
            },
            "wall_temperature_K": T,
            "endTime_s": "800",
            "n_cells": len(V),
            "mesh": g.get('mesh_note', 'axisymmetric wedge +/-1.5 deg sector, axis=z, '
                                       'r 0-0.5mm cells to 26mm + 3x9mm to 53mm wall, '
                                       'axial 7.5/1.5/6mm zones'),
            "m0_kg": m0,
            "theta_scale_for_extensive_quantities": 120,
            "probe_positions_m": [list(p) for p in pts],
            "probe_cell_ids": pids,
            "yields_method": "V = 1/3 sum(Cf.Sf) cell volumes from polyMesh; "
                             "m_i = int rhos*(1-porosityF)*Yi dV",
            "n_time_samples": len(rows)
        }
        with open(os.path.join(outdir, 'meta.json'), 'w', encoding='utf-8') as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
            f.write('\n')

        print('%dK  n=%d  m0=%.6e  end=%.3f  Ts_avg_end=%.1f  probes=%s'
              % (T, len(rows), m0, rows[-1]['m_tot']/m0, rows[-1]['Ts_avg'], pids))

if __name__ == '__main__':
    main()

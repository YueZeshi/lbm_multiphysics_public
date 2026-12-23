#!/usr/bin/env python3
"""Export 3D (decomposed, 4 processors) macro-TGA results into a tidy CSV.

No reconstructPar is available (the v2606 tree ships no applications/), so the
four processor sub-meshes are read directly and their extensive quantities summed.
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ofstat

# Runs under the Windows venv python (D:/ paths) — Linux-side /mnt/d is not
# visible to it, and vice versa. Detect which side we are on.
if os.path.isdir('/home/yzs/dev/benchmarks/v2606'):
    BASE = '/home/yzs/dev/benchmarks/v2606'
    OUT  = '/mnt/d/YZS/lbm_multiphysics/docs/audit/data'
else:
    BASE = r'\\wsl.localhost\Ubuntu2204\home\yzs\dev\benchmarks\v2606'
    OUT  = 'D:/YZS/lbm_multiphysics/docs/audit/data'
LEVELS = [('UP3D',736), ('T633_3D',633), ('T688_3D',688),
          ('T783_3D',783), ('T831_3D',831), ('T879_3D',879)]

def times(case):
    """Time directories live INSIDE processorN/ (the case root has no time dirs
    because the run was never reconstructed). Take the intersection over the four
    processors so every tag is complete on all of them."""
    per = []
    for i in range(4):
        s = set()
        for d in os.listdir(os.path.join(case, 'processor%d' % i)):
            try: v = float(d)
            except ValueError: continue
            if os.path.isdir(os.path.join(case, 'processor%d' % i, d)): s.add(v)
        per.append(s)
    common = set.intersection(*per) if per else set()
    return sorted((v, ('%g' % v)) for v in common)

def main():
    for case, K in LEVELS:
        root = os.path.join(BASE, case)
        if not os.path.isdir(root):
            print('skip', case); continue
        ts = times(root)
        if not ts:
            print('no time dirs', case); continue
        gs = [ofstat.geometry(os.path.join(root, 'processor%d' % i)) for i in range(4)]
        eps0 = [ofstat.scalar_list(ofstat.read_scalar(
                    os.path.join(root, 'processor%d' % i, '0/porosityF0')), gs[i]['nC'])
                for i in range(4)]
        best = None
        for i, g in enumerate(gs):
            for ci, c in enumerate(g['C']):
                r2 = c[0]**2 + c[1]**2 + c[2]**2
                if best is None or r2 < best[0]: best = (r2, i, ci)
        _, bp, bc = best
        print('%s (level %d K): %d time dirs, centre cell = proc%d/%d' % (case, K, len(ts), bp, bc))
        rows = []
        for t, tag in ts:
            tot = wood = c1 = ch = 0.0
            Tc = Tsc = None
            for i, g in enumerate(gs):
                def sc(n, i=i, g=g, tag=tag):
                    return ofstat.scalar_list(ofstat.read_scalar(
                        os.path.join(root, 'processor%d' % i, tag, n)), g['nC'])
                T = sc('T'); Ts = sc('Ts'); por = sc('porosityF')
                w = sc('Ywood'); c1_ = sc('Ychar1'); ch_ = sc('Ychar')
                # rhos is the MIXTURE solid density (varies with composition);
                # Y_i are normalised mass fractions with sum(Y_i)=1, so
                #   m_i = int rhos*(1-eps)*Y_i dV   (the reference dataset's own
                # yields_method). Using a constant 1050 instead would make
                # m_total constant in time and hide the mass loss.
                rs = sc('rhos') if os.path.exists(os.path.join(
                        root, 'processor%d' % i, tag, 'rhos')) else None
                V = g['V']
                for ci in range(g['nC']):
                    e = eps0[i][ci]
                    if e >= 0.5: continue
                    s = 1.0 - e
                    r = rs[ci] if rs is not None else 1050.0
                    if r <= 0.0: continue
                    wood += r * s * w[ci] * V[ci]
                    c1   += r * s * c1_[ci] * V[ci]
                    ch   += r * s * ch_[ci] * V[ci]
                if i == bp:
                    Tc = T[bc]; Tsc = Ts[bc]
            tot = wood + c1 + ch
            rows.append((t, tot, wood, c1, ch, Tc, Tsc))
        m0 = rows[0][1]
        with open(os.path.join(OUT, 'of_3d_level%d.csv' % K), 'w', encoding='utf-8') as f:
            f.write('time_s,m_total_kg,m_wood_kg,m_char1_kg,m_char_kg,'
                    'm_total_m0,m_wood_m0,m_char1_m0,m_char_m0,'
                    'T_gas_center_K,T_solid_center_K,n_cells,n_processors\n')
            for (t, tot, wood, c1, ch, Tc, Tsc) in rows:
                f.write('%.2f,%.6e,%.6e,%.6e,%.6e,%.6f,%.6f,%.6f,%.6f,%s,%s,%d,%d\n' % (
                    t, tot, wood, c1, ch, tot/m0, wood/m0, c1/m0, ch/m0,
                    ('%.3f' % Tc) if Tc is not None else '',
                    ('%.3f' % Tsc) if Tsc is not None else '',
                    sum(g['nC'] for g in gs), len(gs)))
        print('   wrote of_3d_level%d.csv  m0=%.6e kg  last m_total_m0=%.6f'
              % (K, m0, rows[-1][1]/m0))

if __name__ == '__main__':
    main()


from pathlib import Path
REF = Path('/mnt/d/YZS/lbm_multiphysics/data/reference/park_macro_tga')

def read_csv(p):
    rows=[]; hdr=None
    for line in open(p, encoding='utf-8'):
        if line.startswith('#'):
            if hdr is None and 'time_s' in line:
                txt=line.lstrip('#').split('(')[0]
                hdr=[h.strip() for h in txt.split(',') if h.strip()]
            continue
        if hdr is None: continue
        rows.append(dict(zip(hdr, [x.strip() for x in line.split(',')])))
    return rows

print('tolerance = 1e-6 relative (CSV carries 7 sig digits per field)')
for lv in (633,688,736,783,831,879):
    d=read_csv(REF/('%dK'%lv)/'ofax'/'mass_yields.csv')
    worst=0.0
    for r in d:
        s=float(r['m_wood_kg'])+float(r['m_char1_kg'])+float(r['m_char_kg'])
        tot=float(r['m_total_kg'])
        rel=abs(s-tot)/max(abs(tot),1e-30)
        worst=max(worst,rel)
    print('  %dK  worst |sum-total|/total = %.2e  -> %s' % (lv, worst, 'OK' if worst<1e-6 else 'FAIL'))

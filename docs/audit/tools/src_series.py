#!/usr/bin/env python3
"""Integrals of the pyrolysis source field per written time."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ofstat as O

def main(case, step):
    g = O.geometry(case); nC = g['nC']; V = g['V']
    ts = sorted([d for d in os.listdir(case) if d.replace('.', '').isdigit()], key=float)
    print('time,inj_all,inj_eps')
    for i, t in enumerate(ts):
        if i % step: continue
        p = os.path.join(case, t)
        try:
            s = O.scalar_list(O.read_scalar(os.path.join(p, 'Srho')), nC)
            ep = O.scalar_list(O.read_scalar(os.path.join(p, 'porosityF')), nC)
        except FileNotFoundError:
            continue
        print('%s,%.6e,%.6e' % (t, sum(s[k]*V[k] for k in range(nC)),
                                sum(s[k]*(1.0-ep[k])*V[k] for k in range(nC))))

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1)

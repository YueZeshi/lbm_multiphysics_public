#!/usr/bin/env python3
"""Scan a porousGasificationFoam log into a tidy CSV time series."""
import sys, re

PAT = {
    'produced': re.compile(r'Total gas mass produced\s+\[kg\] = (\S+)'),
    'lost':     re.compile(r'Total solid mass lost\s+\[kg\] = (\S+)'),
    'rate':     re.compile(r'Realese rate of pyrolysis gases\s+\[kg/s\] = (\S+)'),
    'Qrel':     re.compile(r'Heat release rate \[J/s\] = (\S+)'),
    'cum':      re.compile(r'time step continuity errors.*cumulative = (\S+)'),
}

def scan(path):
    t = None
    rows = []
    cur = {}
    for line in open(path, encoding='utf-8', errors='replace'):
        m = re.match(r'^Time = (\S+)', line)
        if m:
            if t is not None:
                rows.append((t, cur)); cur = {}
            t = float(m.group(1)); continue
        if t is None:
            continue
        m = re.search(r'rho max/min : (\S+) (\S+)', line)
        if m:
            cur['rhoMax'] = float(m.group(1)); cur['rhoMin'] = float(m.group(2)); continue
        for k, rx in PAT.items():
            m = rx.search(line)
            if m:
                cur[k] = float(m.group(1)); break
        else:
            m = re.search(r'T gas min/max = (\S+), (\S+)', line)
            if m:
                cur['Tgmin'] = float(m.group(1)); cur['Tgmax'] = float(m.group(2))
    if t is not None:
        rows.append((t, cur))
    return rows

if __name__ == '__main__':
    path = sys.argv[1]
    step = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    rows = scan(path)
    print('time,produced,lost,rate,Qrel,rhoMax,rhoMin,cumContErr,Tgmin,Tgmax')
    for i, (t, c) in enumerate(rows):
        if i % step: continue
        print('%g,%.9e,%.9e,%.9e,%.6e,%.6e,%.6e,%.6e,%.3f,%.3f' % (
            t, c.get('produced', float('nan')), c.get('lost', float('nan')),
            c.get('rate', float('nan')), c.get('Qrel', float('nan')),
            c.get('rhoMax', float('nan')), c.get('rhoMin', float('nan')),
            c.get('cum', float('nan')), c.get('Tgmin', float('nan')),
            c.get('Tgmax', float('nan'))))
    print('# rows=%d  tmax=%g' % (len(rows), rows[-1][0] if rows else -1), file=sys.stderr)

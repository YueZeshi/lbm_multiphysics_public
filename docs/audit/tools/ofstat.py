#!/usr/bin/env python3
"""Minimal OpenFOAM-ascii post-processing: mesh geometry + field statistics.

Usage:
  ofstat.py geom  <case>
  ofstat.py stat  <case> <time> [<time> ...]
  ofstat.py series <case> <t0> <t1> <stride>
"""
import os, re, sys, math

TOK = re.compile(r'[()]|[^\s()]+')

def _clean(t):
    t = re.sub(r'/\*.*?\*/', ' ', t, flags=re.S)
    t = re.sub(r'//[^\n]*', ' ', t)
    return re.sub(r'#include\S*', ' ', t)

def _toks(txt):
    return TOK.findall(_clean(txt))

def _parse(toks, i):
    assert toks[i] == '(', (i, toks[i-3:i+3])
    i += 1
    out = []
    while toks[i] != ')':
        if toks[i] == '(':
            sub, i = _parse(toks, i)
            out.append(sub)
        else:
            out.append(toks[i]); i += 1
    return out, i + 1

def _first_list_after(toks, key):
    for k in range(len(toks)):
        if toks[k].rstrip(';') == key:
            j = k + 1
            while j < len(toks) and toks[j] != '(':
                j += 1
            if j >= len(toks):
                break
            return _parse(toks, j)[0]
    raise ValueError('no list after %r' % key)

def _all_lists(toks):
    """all top-level parenthesised lists in file order"""
    res = []
    i = 0
    while i < len(toks):
        if toks[i] == '(':
            sub, i = _parse(toks, i)
            res.append(sub)
        else:
            i += 1
    return res

# ---------------- file readers ----------------
def read_points(p):
    txt = open(p, encoding='utf-8', errors='replace').read()
    lst = _first_list_after(_toks(txt), 'points')
    return [(float(a), float(b), float(c)) for a, b, c in lst]

def _flat_ints(lst):
    out = []
    i = 0
    while i < len(lst):
        e = lst[i]
        if isinstance(e, list):
            out.extend(_flat_ints(e)); i += 1
        elif i + 1 < len(lst) and isinstance(lst[i+1], list):
            i += 1
        else:
            out.append(int(e)); i += 1
    return out

def read_faces(p):
    txt = open(p, encoding='utf-8', errors='replace').read()
    lst = _first_list_after(_toks(txt), 'faces')
    out = []
    i = 0
    while i < len(lst):
        e = lst[i]
        if isinstance(e, list):
            out.append([int(x) for x in e]); i += 1
        elif i + 1 < len(lst) and isinstance(lst[i+1], list):
            out.append([int(x) for x in lst[i+1]]); i += 2
        else:
            i += 1
    return out

def read_ints(p, key=None):
    txt = open(p, encoding='utf-8', errors='replace').read()
    toks = _toks(txt)
    if key:
        lst = _first_list_after(toks, key)
    else:
        # skip FoamFile dict, take the first list after it
        depth = 0; start = None
        for k, t in enumerate(toks):
            if t == '{': depth += 1
            elif t == '}':
                depth -= 1
                if depth == 0 and 'FoamFile' in toks[:k]:
                    start = k + 1
                    break
        if start is None:
            start = 0
        j = start
        while toks[j] != '(':
            j += 1
        lst = _parse(toks, j)[0]
    return _flat_ints(lst)

def _field_body(p):
    txt = open(p, encoding='utf-8', errors='replace').read()
    m = re.search(r'internalField\s+(.*)', txt, flags=re.S)
    if not m:
        raise ValueError('no internalField in ' + p)
    return _toks(m.group(1))

def read_scalar(p):
    toks = _field_body(p)
    if toks[0] == 'uniform':
        return ('uniform', float(toks[1].rstrip(';')))
    lst, _ = _parse(toks, toks.index('('))
    return ('list', [float(x) for x in lst])

def read_vector(p):
    toks = _field_body(p)
    if toks[0] == 'uniform':
        if toks[1] == '(':
            lst, _ = _parse(toks, 1)
            return ('uniform', (float(lst[0]), float(lst[1]), float(lst[2])))
        return ('uniform', (float(toks[1].rstrip(';')), float(toks[2].rstrip(';')), float(toks[3].rstrip(';'))))
    lst, _ = _parse(toks, toks.index('('))
    return ('list', [(float(a), float(b), float(c)) for a, b, c in lst])


def _block(toks, i):
    assert toks[i] == '{'
    i += 1
    ent = []
    while toks[i] != '}':
        t = toks[i]
        if t == '{':
            sub, i = _block(toks, i); ent.append(sub)
        elif t == '(':
            sub, i = _parse(toks, i); ent.append(sub)
        else:
            ent.append(t); i += 1
    return ent, i + 1

def read_boundary_scalars(p):
    """patch name -> ('uniform',v) or ('list',[...]) from a surfaceScalarField"""
    toks = _toks(open(p, encoding='utf-8', errors='replace').read())
    i = toks.index('boundaryField')
    while toks[i] != '{':
        i += 1
    ent, _ = _block(toks, i)
    out = {}
    k = 0
    while k + 1 < len(ent):
        name = ent[k]; blk = ent[k+1]
        if not isinstance(blk, list):
            k += 1; continue
        vals = None
        for m, e in enumerate(blk):
            if e == 'uniform':
                vals = ('uniform', float(blk[m+1].rstrip(';'))); break
            if e == 'nonuniform':
                for mm in range(m, len(blk)):
                    if isinstance(blk[mm], list):
                        vals = ('list', [float(x) for x in blk[mm]]); break
                break
        out[name] = vals
        k += 2
    return out

def read_patch_info(case):
    p = os.path.join(case, 'constant/polyMesh/boundary')
    toks = _toks(open(p, encoding='utf-8', errors='replace').read())
    info = {}; cur = None; depth = 0; i = 0
    while i < len(toks):
        t = toks[i]
        if t == '{':
            depth += 1; i += 1; continue
        if t == '}':
            depth -= 1; i += 1; continue
        if depth == 0 and i + 1 < len(toks) and toks[i+1] == '{':
            cur = t; info[cur] = {}; depth = 1; i += 2; continue
        if depth == 1 and cur and t in ('nFaces', 'startFace'):
            info[cur][t] = int(toks[i+1].rstrip(';')); i += 2; continue
        i += 1
    return {k: v for k, v in info.items() if 'nFaces' in v}

# ---------------- geometry ----------------
def cross(a, b):
    return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])

def sub(a, b): return (a[0]-b[0], a[1]-b[1], a[2]-b[2])
def dot(a, b): return a[0]*b[0]+a[1]*b[1]+a[2]*b[2]

def geometry(case):
    pm = os.path.join(case, 'constant/polyMesh')
    P = read_points(os.path.join(pm, 'points'))
    F = read_faces(os.path.join(pm, 'faces'))
    own = read_ints(os.path.join(pm, 'owner'))
    nei = read_ints(os.path.join(pm, 'neighbour'))
    nC = max(max(own), max(nei)) + 1
    Sf = [None]*len(F); Cf = [None]*len(F); area = [0.0]*len(F)
    for fi, f in enumerate(F):
        pts = [P[k] for k in f]
        p0 = pts[0]
        sv = (0.0, 0.0, 0.0); sc = (0.0, 0.0, 0.0); wt = 0.0
        for k in range(1, len(pts)-1):
            a = sub(pts[k], p0); b = sub(pts[k+1], p0)
            av = cross(a, b)
            ar = math.sqrt(dot(av, av)) * 0.5
            c = ((p0[0]+pts[k][0]+pts[k+1][0])/3.0,
                 (p0[1]+pts[k][1]+pts[k+1][1])/3.0,
                 (p0[2]+pts[k][2]+pts[k+1][2])/3.0)
            sv = (sv[0]+av[0]*0.5, sv[1]+av[1]*0.5, sv[2]+av[2]*0.5)
            sc = (sc[0]+c[0]*ar, sc[1]+c[1]*ar, sc[2]+c[2]*ar)
            wt += ar
        Sf[fi] = sv; area[fi] = wt
        Cf[fi] = (sc[0]/wt, sc[1]/wt, sc[2]/wt) if wt > 0 else (0, 0, 0)
    V = [0.0]*nC
    Cs = [(0.0, 0.0, 0.0)]*nC
    for fi in range(len(F)):
        d = dot(Sf[fi], Cf[fi])
        o = own[fi]
        V[o] += d/3.0
        Cs[o] = (Cs[o][0]+d*Cf[fi][0], Cs[o][1]+d*Cf[fi][1], Cs[o][2]+d*Cf[fi][2])
        if fi < len(nei):
            n = nei[fi]
            V[n] -= d/3.0
            Cs[n] = (Cs[n][0]-d*Cf[fi][0], Cs[n][1]-d*Cf[fi][1], Cs[n][2]-d*Cf[fi][2])
    C = []
    for ci in range(nC):
        v = V[ci]
        if abs(v) > 1e-300:
            C.append((Cs[ci][0]/(3*v), Cs[ci][1]/(3*v), Cs[ci][2]/(3*v)))
        else:
            C.append((0.0, 0.0, 0.0))
    return dict(P=P, F=F, own=own, nei=nei, Sf=Sf, Cf=Cf, area=area, V=V, C=C,
                nC=nC, patches=read_patch_info(case))

def scalar_list(v, n):
    if v[0] == 'uniform':
        return [v[1]]*n
    return v[1]

def vector_list(v, n):
    if v[0] == 'uniform':
        return [v[1]]*n
    return v[1]

def cmd_geom(case):
    g = geometry(case)
    print('cells      %d' % g['nC'])
    print('points     %d' % len(g['P']))
    print('faces      %d' % len(g['F']))
    print('sum V      %.9e' % sum(g['V']))
    print('V min/max  %.6e %.6e' % (min(g['V']), max(g['V'])))
    for k, v in g['patches'].items():
        print('patch %-12s nFaces %5d startFace %6d  area %.6e'
              % (k, v['nFaces'], v['startFace'],
                 sum(g['area'][v['startFace']:v['startFace']+v['nFaces']])))
    pf = read_scalar(os.path.join(case, '0/porosityF0'))
    eps0 = scalar_list(pf, g['nC'])
    pel = [i for i in range(g['nC']) if eps0[i] < 0.5]
    print('pellet cells %d  V %.6e' % (len(pel), sum(g['V'][i] for i in pel)))
    return g

def _stats(xs, w=None):
    n = len(xs)
    if n == 0: return (float('nan'),)*4
    if w is None:
        return (min(xs), max(xs), sum(xs)/n, n)
    W = sum(w)
    return (min(xs), max(xs), sum(a*b for a, b in zip(xs, w))/W, n)

def pellet_surface_faces(g):
    own, nei, pel = g['own'], g['nei'], g['pellet']
    ps = set(pel)
    nr = len(nei)
    faces = []
    for fi in range(nr):
        o, n = own[fi], nei[fi]
        if (o in ps) != (n in ps):
            faces.append((fi, 1.0 if o in ps else -1.0))
    return faces

R_UNIV = 8314.47
MW = 28.0134
RS = R_UNIV / MW

def cmd_stat(case, times):
    g = geometry(case)
    nC = g['nC']; V = g['V']; Sf = g['Sf']; own = g['own']
    eps0 = scalar_list(read_scalar(os.path.join(case, '0/porosityF0')), nC)
    pel = [i for i in range(nC) if eps0[i] < 0.5]; ps = set(pel)
    g['pellet'] = pel
    psf = pellet_surface_faces(g)
    pins = g['patches'].get('inlet'); pout = g['patches'].get('outlet')
    print('time,nPel,Mtot,Mpel,Mgas,Nb,Umean,Umax,pmax,pmin,p2p,rhoMinPel,rhoMaxPel,'
          'TminPel,TmaxPel,mout,minn,msurf,moutG,minnG,msurfG,Srhomax')
    for t in times:
        d = os.path.join(case, t)
        p = scalar_list(read_scalar(os.path.join(d, 'p')), nC)
        T = scalar_list(read_scalar(os.path.join(d, 'T')), nC)
        U = vector_list(read_vector(os.path.join(d, 'U')), nC)
        eps = scalar_list(read_scalar(os.path.join(d, 'porosityF')), nC)
        yg = scalar_list(read_scalar(os.path.join(d, 'gas')), nC)
        yt = scalar_list(read_scalar(os.path.join(d, 'targas')), nC)
        try:
            phiv = read_scalar(os.path.join(d, 'phi'))
            ph = phiv[1] if phiv[0] == 'list' else [phiv[1]]*len(g['nei'])
            bphi = read_boundary_scalars(os.path.join(d, 'phi'))
        except (FileNotFoundError, KeyError, IndexError):
            ph = None; bphi = {}
        rho = [p[i]/(RS*T[i]) for i in range(nC)]
        rhoe = [rho[i]*eps[i] for i in range(nC)]
        Mtot = sum(rhoe[i]*V[i] for i in range(nC))
        Mpel = sum(rhoe[i]*V[i] for i in pel)
        Mgas = sum(rhoe[i]*V[i]*(yg[i]+yt[i]) for i in range(nC))
        Nb = sum(rhoe[i]*V[i] for i in range(nC) if i not in ps)
        umag = [math.sqrt(u[0]**2+u[1]**2+u[2]**2) for u in U]
        um = min(umag[i] for i in pel); ux = max(umag[i] for i in pel)
        ua = sum(umag[i] for i in pel)/len(pel)
        def pflux(name, sign):
            v = bphi.get(name)
            if v is None: return 0.0
            if v[0] == 'uniform':
                return sign*v[1]*g['patches'][name]['nFaces']
            return sign*sum(v[1])
        def pflux_y(name, sign, yf):
            v = bphi.get(name)
            if v is None: return 0.0
            nf = g['patches'][name]['nFaces']; sf = g['patches'][name]['startFace']
            if v[0] == 'uniform':
                vals = [v[1]]*nf
            else:
                vals = v[1]
            t = 0.0
            for k in range(min(nf, len(vals))):
                o = own[sf+k]
                t += vals[k]*yf[o]
            return sign*t
        mout = pflux('outlet', +1.0); minn = pflux('inlet', -1.0)
        msurf = float('nan') if ph is None else sum(sgn*ph[fi] for fi, sgn in psf)
        ygt = [yg[i]+yt[i] for i in range(nC)]
        moutG = pflux_y('outlet', +1.0, ygt); minnG = pflux_y('inlet', -1.0, ygt)
        msurfG = float('nan')
        if ph is not None:
            msurfG = sum(sgn*ph[fi]*ygt[own[fi]] for fi, sgn in psf)
        try:
            srh = read_scalar(os.path.join(d, 'Srho'))
            sv = srh[1] if srh[0] == 'list' else [srh[1]]
            srhmax = max(sv)
        except (FileNotFoundError, KeyError, IndexError):
            srhmax = float('nan')
        pmax, pmin = max(p), min(p)
        print('%s,%d,%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.7e,%.7e,%.4e,%.6e,%.6e,%.3f,%.3f,'
              '%.6e,%.6e,%.6e,%.6e,%.6e,%.6e,%.4e'
              % (t, len(pel), Mtot, Mpel, Mgas, Nb, ua, ux, pmax, pmin, pmax-pmin,
                 min(rhoe[i] for i in pel), max(rhoe[i] for i in pel),
                 min(T[i] for i in pel), max(T[i] for i in pel),
                 mout, minn, msurf, moutG, minnG, msurfG, srhmax))

def cmd_series(case):
    ts = [d for d in os.listdir(case) if re.match(r'^[0-9]+(\.[0-9]+)?$', d)]
    ts.sort(key=float)
    cmd_stat(case, ts)

if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'geom':
        cmd_geom(sys.argv[2])
    elif cmd == 'series':
        cmd_series(sys.argv[2])
    elif cmd == 'stat':
        cmd_stat(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit('unknown command')

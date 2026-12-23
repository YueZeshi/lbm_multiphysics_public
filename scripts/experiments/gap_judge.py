"""Judge GAP-1 (design 8.46) from the two gap arms: P0..P4 plus the falsifier leg.

Role:
    Reads the narrow-gap (N) and wide-gap (W) 150 s legs and mechanically evaluates
    the criteria pre-registered in docs/design/acceptance_rescoping_2026-11-23.md
    section 8.46.3: P0 tool self-check (W clearance), P1 the 20 s interstitial gap in
    the 11.7-12.2 mm shell (the mechanism term), P2/P3 the equatorial surface at 20 s
    and 150 s, P4 the core temperature at 150 s, and the falsifier leg (< 5 K of early
    surface motion => INCONCLUSIVE-BY-SETUP).  Surface readings use cb_judge.surface_point
    (the nearest solid cell at r = 12.2 mm in the equatorial plane) so the ruler is the
    same one C-B1/C-B2 use; the core reading comes from the frame, because on a dt whose
    1 s sampling interval is not an integer number of steps the sampler's last row sits
    ~0.8 s short of 150 s (audit 5.167.2).
Callers:
    operator (acceptance work, design 8.46 / audit 5.167); imported by nothing.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path('scripts/experiments')))
import numpy as np
from cb_judge import surface_point
from ref_shape_judge import at_time, center_csv, frame_root, read_sampling
from surface_depth_profile import find_frame, parse_leg

V_REF, V_SCALE = 250.0, 2050.0


def frame(leg, t, tol):
    p, stamp = find_frame(frame_root(leg), t, leg['dt'], tol)
    with np.load(p, allow_pickle=False) as d:
        ts = V_REF + np.asarray(d['TS_S'], dtype=np.float64) * V_SCALE
        tf = V_REF + np.asarray(d['TF_S'], dtype=np.float64) * V_SCALE
        solid = np.asarray(d['solid'], dtype=np.float64)
    return ts, tf, solid, stamp


def centre_from_frame(ts, dx, centre):
    """Temperature of the cell nearest the particle centre (the frame convention, not the sampler)."""
    idx = [max(0, min(int(round(centre[i] / dx - 0.5)), ts.shape[i] - 1)) for i in range(3)]
    return float(ts[idx[0], idx[1], idx[2]])


def shell_gap(ts, tf, solid, dx, centre, layers=2):
    """Interstitial gas-solid gap in the outermost solid cell shells (rank, not millimetres).

    The shell must be defined by solid-cell rank: cell centres sit on a half-cell offset, so the
    solid radii are 0.5 + k*dx (dx = 1.0 mm gives 11.5 / 12.5 mm) and no solid cell ever falls in
    [11.7, 12.2) mm -- an absolute band makes the mechanism term silently NA (audit 5.167 family).
    Both GAP arms share dx, so the rank definition keeps the A/B valid.
    """
    nx, ny, nz = ts.shape
    x = (np.arange(nx) + 0.5) * dx
    y = (np.arange(ny) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
    r = np.sqrt((X - centre[0]) ** 2 + (Y - centre[1]) ** 2 + (Z - centre[2]) ** 2)
    rs = np.unique(np.round(r[solid > 1e-6], 9))
    if rs.size < 2:
        return None, None, 0
    keep = rs[-layers:]
    m = (solid > 1e-6) & (r >= keep[0] - 1e-9)
    if not m.any():
        return None, None, 0
    ts_s = float(np.average(ts[m], weights=solid[m]))
    tg_i = float(tf[m].mean())
    return tg_i - ts_s, tg_i, int(m.sum())


def surf(leg, t, args, dx):
    try:
        v = surface_point(leg, t, args)
    except SystemExit:
        v = None
    return v


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--n', required=True, help='narrow-gap leg dir')
    ap.add_argument('--w', required=True, help='wide-gap leg dir')
    ap.add_argument('--n-centre', type=float, nargs=3, required=True)
    ap.add_argument('--w-centre', type=float, nargs=3, required=True)
    ap.add_argument('--n-clear', type=float, required=True, help='clearance [m]')
    ap.add_argument('--w-clear', type=float, required=True)
    ap.add_argument('--dx', type=float, default=1.5e-3)
    ap.add_argument('--dt', type=float, default=3.75e-3)
    ap.add_argument('--tol', type=float, default=0.8)
    args = ap.parse_args(argv)

    arms = {}
    for label, d, ctr, clr in (('N', args.n, args.n_centre, args.n_clear),
                               ('W', args.w, args.w_centre, args.w_clear)):
        leg = parse_leg('%s=%s:3d:%r:%r' % (label, d, args.dx, args.dt))
        ns = argparse.Namespace(centre=ctr, centre_z=ctr[2], tol=args.tol)
        row = {'clear': clr, 'leg': leg, 'ns': ns}
        for t in (20.0, 150.0):
            try:
                ts, tf, solid, stamp = frame(leg, t, args.tol)
                row['t%d' % int(t)] = stamp
                row['surf%d' % int(t)] = surf(leg, t, ns, args.dx)
                if t == 150.0:
                    row['cent150'] = centre_from_frame(ts, args.dx, ctr)
                    row['cent_src'] = 'frame@%.2f s' % row['t150']
                if t == 20.0:
                    g, tg, n = shell_gap(ts, tf, solid, args.dx, ctr)
                    row['gap20'] = g
                    row['shell_n'] = n
            except SystemExit:
                row['surf%d' % int(t)] = None
                if t == 20.0:
                    row['gap20'] = None
        if row.get('cent150') is None:
            base = Path(d) / 'T783' if (Path(d) / 'T783').is_dir() else Path(d)
            row['cent150'] = at_time(read_sampling(center_csv(base)), 150.0, args.tol)
            row['cent_src'] = 'sampler CSV (frame missing)'
        arms[label] = row

    n, w = arms['N'], arms['W']
    print('arm N: clearance %.2f mm  t20=%s sur20=%s gap20=%s (n=%s) sur150=%s cent150=%s'
          % (n['clear'] * 1e3, n.get('t20'), n.get('surf20'), n.get('gap20'), n.get('shell_n'),
             n.get('surf150'), n['cent150']))
    print('arm W: clearance %.2f mm  t20=%s sur20=%s gap20=%s (n=%s) sur150=%s cent150=%s'
          % (w['clear'] * 1e3, w.get('t20'), w.get('surf20'), w.get('gap20'), w.get('shell_n'),
             w.get('surf150'), w['cent150']))
    print('')

    def verdict(name, ok, msg):
        print('%s: %s -- %s' % (name, 'PASS' if ok else 'FAIL', msg))
        return ok

    missing = [k for k in ('surf20', 'surf150', 'gap20', 'cent150')
               if n.get(k) is None or w.get(k) is None]
    if missing:
        print('NOT JUDGEABLE: missing %s' % ', '.join(missing))
        return 2
    p0 = abs(w['clear'] - 0.0398) <= 3e-4
    verdict('GAP-P0', p0, 'wide clearance %.2f mm vs registered 39.8 +/- 0.3 mm' % (w['clear'] * 1e3))
    p1 = abs(w['gap20']) <= 0.5 * abs(n['gap20'])
    verdict('GAP-P1', p1, '|gap@20| W %.2f vs 0.5*N %.2f K' % (abs(w['gap20']), 0.5 * abs(n['gap20'])))
    p2 = w['surf20'] <= n['surf20'] - 10.0
    verdict('GAP-P2', p2, 'surface@20 W %.2f vs N %.2f (need <= N-10 = %.2f K)'
            % (w['surf20'], n['surf20'], n['surf20'] - 10.0))
    p3 = w['surf150'] >= n['surf150'] - 5.0
    verdict('GAP-P3', p3, 'surface@150 W %.2f vs N %.2f (need >= N-5 = %.2f K)'
            % (w['surf150'], n['surf150'], n['surf150'] - 5.0))
    p4 = abs(w['cent150'] - n['cent150']) <= 8.0
    verdict('GAP-P4', p4, 'centre@150 |d| %.2f K (need <= 8)' % abs(w['cent150'] - n['cent150']))
    drop = w['surf20'] - n['surf20']
    if drop > -5.0:
        print('FALSIFIER: 20 s surface moves only %+.2f K (< 5 K) => C-B2 stays open on the gas side;'
              ' record INCONCLUSIVE-BY-SETUP (L19 gas-side), design 8.46.4' % drop)
    return 0


if __name__ == '__main__':
    sys.exit(main())

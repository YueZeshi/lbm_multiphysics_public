# -*- coding: utf-8 -*-
"""Pick the oblique projection used by `gen_stencils.py` for the 3D stencils.

The choice is driven by the minimum pixel distance between the 18 D3Q19 arrow
tips once the stencil is fitted to a 196px box — that, not the raw angle, is
what decides whether the figure reads cleanly.  The global rotation of the whole
figure is a free degree of freedom, so the X axis is pinned at 0 deg; only the
relative angles of Y and Z are searched.

Run once to justify / re-derive MX, MY, MZ in `gen_stencils.py`:

    python scripts/design/search_projection.py

Selected result : gap 13.8 deg, min tip sep 23.2 px,
k = 50.17 -> Y=(-0.6688, 0.6022), Z=(-0.2847, -1.0625).
"""

import itertools
import math

DIRS = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
for a in (1, -1):
    for b in (1, -1):
        DIRS.append((a, b, 0))
        DIRS.append((a, 0, b))
        DIRS.append((0, a, b))
CORNERS = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
ALLP = DIRS + CORNERS

FIT = 196.0  # box the stencil must fit into (viewBox is 240 wide)
MIN_LEN = 33.0  # shortest acceptable on-screen arrow length (px)

feasible = []
for ty_d in range(96, 157, 3):
    for tz_d in range(216, 273, 3):
        cy, sy = math.cos(math.radians(ty_d)), math.sin(math.radians(ty_d))
        cz, sz = math.cos(math.radians(tz_d)), math.sin(math.radians(tz_d))
        for ay in [0.70 + 0.05 * i for i in range(17)]:
            for az in [0.70 + 0.05 * i for i in range(17)]:
                # projection matrix columns (X, Y, Z)
                mx = (1.0, 0.0)
                my = (ay * cy, ay * sy)
                mz = (az * cz, az * sz)

                def proj(v, mx=mx, my=my, mz=mz):
                    return (
                        mx[0] * v[0] + my[0] * v[1] + mz[0] * v[2],
                        mx[1] * v[0] + my[1] * v[1] + mz[1] * v[2],
                    )

                pts = [proj(v) for v in ALLP]
                xs = [p[0] for p in pts]
                ys = [p[1] for p in pts]
                span = max(max(xs) - min(xs), max(ys) - min(ys))
                k = FIT / span

                tips = [(p[0] * k, p[1] * k) for p in pts[:18]]
                lens = [math.hypot(*t) for t in tips]
                if min(lens) < MIN_LEN:
                    continue
                if max(lens) / min(lens) > 2.6:
                    continue
                # angular gaps between the 18 screen directions
                gap = min(
                    abs(
                        math.degrees(
                            math.atan2(tips[b][1], tips[b][0]) - math.atan2(tips[a][1], tips[a][0])
                        )
                    )
                    % 360
                    for a, b in itertools.combinations(range(18), 2)
                )
                gap = min(gap, 360 - gap)
                worst = 1e9
                for a, b in itertools.combinations(range(18), 2):
                    d = math.hypot(tips[a][0] - tips[b][0], tips[a][1] - tips[b][1])
                    if d < worst:
                        worst = d
                feasible.append((gap, worst, ty_d, tz_d, ay, az, k, min(lens), max(lens)))

feasible.sort(key=lambda r: -r[0])
print("=== max angular separation (ratio<=2.6) ===")
for r in feasible[:8]:
    print(
        "  gap={:.1f} tip={:.1f} ty={} tz={} ay={:.2f} az={:.2f} "
        "k={:.2f} len={:.1f}..{:.1f}".format(*r)
    )

for floor in (22.0, 20.0, 18.0):
    ok = [r for r in feasible if r[1] >= floor]
    if ok:
        r = max(ok, key=lambda r: r[0])
        print(
            "tip>={:.0f}: gap={:.1f} tip={:.1f} ty={} tz={} ay={:.2f} az={:.2f} "
            "k={:.2f} len={:.1f}..{:.1f}".format(floor, *r)
        )
    else:
        print("tip>={:.0f}: none".format(floor))

best = max(feasible, key=lambda r: r[0])
gap, worst, ty_d, tz_d, ay, az, k = best[:7]
cy, sy = math.cos(math.radians(ty_d)), math.sin(math.radians(ty_d))
cz, sz = math.cos(math.radians(tz_d)), math.sin(math.radians(tz_d))
mx, my, mz = (1.0, 0.0), (ay * cy, ay * sy), (az * cz, az * sz)
print("matrix cols X={} Y=({:.4f},{:.4f}) Z=({:.4f},{:.4f})".format(mx, my[0], my[1], mz[0], mz[1]))


def proj(v):
    return (mx[0] * v[0] + my[0] * v[1] + mz[0] * v[2], mx[1] * v[0] + my[1] * v[1] + mz[1] * v[2])


angs = sorted((math.degrees(math.atan2(p[1], p[0])) % 360) for p in (proj(v) for v in DIRS))
print("screen angles:", [round(a, 1) for a in angs])
gaps = [round(angs[i + 1] - angs[i], 1) for i in range(17)]
gaps.append(round(360 - angs[-1] + angs[0], 1))
print("gaps:", sorted(gaps))

"""Role: Read the OpenFOAM and Park reference packages and report each source's own
       F3 excursion -- the centre peak against its OWN surface peak, plus the
       wall-referenced peak -- so our schemes can be compared against a reference
       that measures the same quantity the same way.
Callers: written for  section 7.3
         (the amplitude gap may not be a kinetics gap).  The campaign's own schemes'
         F3 lives in scripts/experiments/ax_exp_feature_score.py (form 2, `pgap`);
         this instrument covers the reference side only, so the two together give one
         row per source.

Why this exists: section 7.3 compares the experiment with OpenFOAM's wall-referenced
peak (its `ofax` solid-centre maximum minus the nominal bath).  Park's own F3 is
defined against the sample SURFACE, not the wall, and the experimental surface sits
6-14 K below its nominal wall all run -- so a wall-referenced comparison flatters
every source.  This instrument re-expresses each reference on Park's own ruler.

Three readings per source, deliberately all printed:
  * `fig3`       -- the digitised Park Fig. 3 centre/surface curves (manifest.csv),
                    the experiment.
  * `*-1s`       -- the checked-in OpenFOAM `temperature_probes_1s.csv`, a linear
                    resample of the adaptive-substep source.
  * `anchors`    -- data/reference/park_macro_tga/anchors.csv, which carries the
                    FULL-RESOLUTION probe maxima that the 1 s resample under-reads
                    (measured 1.9-40.0 K on the solid-centre channel).  The
                    full-resolution source file itself is NOT in the package, so the
                    two cannot be adjudicated against each other here.

Exit codes: 0 = table printed, 2 = NO TEETH (no reference row was readable).
Output is ASCII only (the Windows console is GBK).
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
BENCH = os.path.join(ROOT, "data", "reference", "park_macro_tga")
LEVELS = (633, 688, 736, 783, 831, 879)

# 0-based columns of the checked-in probe files:
#   # time_s, T_gas_center_K, T_gas_mid_K, T_gas_surface_K,
#     Ts_solid_center_K, Ts_solid_mid_K, Ts_solid_surface_K
COL_TS_CENTER = 4
COL_TS_SURFACE = 6


def rows(path):
    """Yield each non-comment, non-blank data row as a list of stripped fields."""
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            yield [c.strip() for c in s.split(",")]


def peak(path, col):
    """(value, t) at the maximum of column `col`, or None if nothing parsed."""
    best = None
    for p in rows(path):
        if len(p) <= col:
            continue
        try:
            t, v = float(p[0]), float(p[col])
        except ValueError:
            continue
        if best is None or v > best[0]:
            best = (v, t)
    return best


def fig3_manifest():
    """(level, probe) -> (peak_K, t_peak_s) from the digitised Fig. 3 manifest."""
    out = {}
    for p in rows(os.path.join(BENCH, "fig3", "manifest.csv")):
        if len(p) < 9 or p[0] == "level_K":
            continue
        try:
            out[(int(float(p[0])), p[1])] = (float(p[6]), float(p[7]))
        except ValueError:
            continue
    return out


def anchors():
    """(level, source) -> {'centre': K, 'surface': K} from anchors.csv.

    anchors.csv has comment lines, then a PLAIN (non-#) header line, then data --
    unlike summary_yields.csv where the header is itself a comment, so the first
    data row must never be mistaken for the header.
    """
    out = {}
    path = os.path.join(BENCH, "anchors.csv")
    header = None
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            p = [c.strip() for c in s.split(",")]
            if header is None:
                header = p
                continue
            r = dict(zip(header, p))
            try:
                lv = int(float(r.get("level_K", "")))
            except ValueError:
                continue
            for key, want in (("Ts_center_peak_K", "centre"), ("Ts_surface_peak_K", "surface")):
                raw = r.get(key, "")
                if not raw:
                    continue
                try:
                    out.setdefault((lv, r.get("source", "?")), {})[want] = float(raw)
                except ValueError:
                    pass
    return out


def line(label, level, centre, surface, t_peak=None):
    """One output row; `pit` is the wall-referenced peak, `pgap` Park's own F3."""
    if centre is None:
        return None
    t_s = "     n/a" if t_peak is None else "%8.1f" % t_peak
    surf_s = "     n/a" if surface is None else "%8.3f" % surface
    pgap = "     n/a" if surface is None else "%+8.3f" % (centre - surface)
    return "  %-18s %5d  %10.3f %s %s  %+8.3f %s" % (
        label, level, centre, t_s, surf_s, centre - level, pgap)


def main(argv):
    read = 0
    print("F3 by source: centre peak vs that source's OWN surface peak")
    print("  source                T[K]   centre[K]  t_peak[s]  surface[K]  pit[K]    pgap[K]")
    print("  " + "-" * 84)

    man = fig3_manifest()
    anc = anchors()

    for lv in LEVELS:
        if not os.path.isdir(os.path.join(BENCH, "%dK" % lv)):
            continue
        c = man.get((lv, "center"))
        s = man.get((lv, "surface"))
        out = line("experiment(fig3)", lv,
                   c[0] if c else None, s[0] if s else None, c[1] if c else None)
        if out:
            print(out)
            read += 1

        for src, sub in (("ofax", "ofax"), ("of3d", "of3d")):
            path = os.path.join(BENCH, "%dK" % lv, sub, "temperature_probes_1s.csv")
            if not os.path.isfile(path):
                continue
            pc = peak(path, COL_TS_CENTER)
            ps = peak(path, COL_TS_SURFACE)
            out = line("%s-1s" % src, lv,
                       pc[0] if pc else None, ps[0] if ps else None, pc[1] if pc else None)
            if out:
                print(out)
                read += 1

        for src in ("experiment", "ofax", "of3d"):
            a = anc.get((lv, src))
            if not a:
                continue
            out = line("%s(anchors)" % src, lv, a.get("centre"), a.get("surface"))
            if out:
                print(out)
                read += 1
        print()

    if read == 0:
        print("VERDICT: NO TEETH -- no reference row was readable under %s" % BENCH)
        return 2
    print("read %d row(s) from %s" % (read, BENCH))
    print("reminder: `anchors` carries the FULL-RESOLUTION probe maxima; the 1s file is a")
    print("resample and under-reads the centre peak by 1.9-40.0 K (see report section 7.3).")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))


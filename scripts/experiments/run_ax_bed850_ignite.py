"""Driver: ax 850 mm packed-bed ignition ladder (leg-2 probe / leg-3 pyrolysis).

Reads PHYSICAL temperatures (get_physical_value) -- the raw TS_S/TF_S arrays hold
the normalized Trange coordinate, so printing them directly understates T by the
whole 1000 K band width.

Writes one JSON object per diagnostic step to <outdir>/records.jsonl (utf-8) and
to stdout.
"""
import sys, os, json, logging, numpy as np
sys.path.insert(0, r"D:/YZS/lbm_multiphysics/src")
from ruamel.yaml import YAML
from LBM.run.runner import SimulationRunner

def species_totals(lb):
    """name -> domain sum, resolved from lb.species so the driver does not care
    which chemistry the config declares (Park-3 has 3 solid species, the
    handoff Phase-3 set has 2)."""
    out = {}
    for sp in lb.species:
        out[sp.name] = float(sp.S.to_numpy().sum())
    return out


def phys(lb, field, field_name):
    f = getattr(lb, field_name)
    if hasattr(f, "get_physical_value"):
        return f.get_physical_value(field)
    return field


def run(cfg_path, steps, outdir, dump_every=20000):
    os.makedirs(outdir, exist_ok=True)
    cfg = YAML().load(open(cfg_path, "r", encoding="utf8"))
    cfg["basic"]["arch"] = "cpu"
    log = logging.getLogger("run")
    runner = SimulationRunner(cfg, log)
    runner.mode = "production"
    runner._load_all()
    runner._load_initial()
    lb = runner.lb
    nr, nz = lb.nr, lb.nz
    dt = float(lb.dt)
    jb = int(round(0.425 / lb.dx))
    jb = min(max(jb, 0), nz - 1)
    jc = [int(round(z / lb.dx)) for z in [0.05, 0.20, 0.425]]
    rec_path = os.path.join(outdir, "records.jsonl")
    with open(rec_path, "w", encoding="utf8") as fh:
        for s in range(1, steps + 1):
            lb.step()
            runner._apply_ramps(lb)
            if s % dump_every == 0 or s == steps:
                TS = phys(lb, lb.TS_S.to_numpy(), "TS")
                TF = phys(lb, lb.TF_S.to_numpy(), "TF")
                rho = lb.rho.to_numpy()
                rec = {"step": s, "time_s": round(s * dt, 3)}
                for tag, j in zip(["z05", "z20", "z425"], jc):
                    rec["TS_%s_axis" % tag] = round(float(TS[0, j]), 3)
                    rec["TS_%s_mid" % tag] = round(float(TS[nr // 2, j]), 3)
                    rec["TS_%s_wall" % tag] = round(float(TS[nr - 1, j]), 3)
                    rec["TF_%s_wall" % tag] = round(float(TF[nr - 1, j]), 3)
                    rec["TF_%s_axis" % tag] = round(float(TF[0, j]), 3)
                tot = species_totals(lb)
                for name, val in tot.items():
                    rec["sp_" + name] = val
                # legacy keys the earlier report tables use (absent -> omitted)
                for name in ("wood", "intermediate", "char", "tar",
                             "syngas", "N2", "H2O"):
                    if name in tot:
                        rec[name] = tot[name]
                rec["solid_mass"] = sum(tot[sp.name] for sp in lb.species
                                        if sp.FIX)
                rec["TS_max"] = round(float(TS.max()), 3)
                rec["TF_max"] = round(float(TF.max()), 3)
                rec["rho_min"] = float(rho.min())
                rec["rho_max"] = float(rho.max())
                line = json.dumps(rec)
                fh.write(line + "\n")
                fh.flush()
                print(line, flush=True)
    np.savez(os.path.join(outdir, "fields_final.npz"),
             TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(),
             rho=lb.rho.to_numpy(), solid=lb.solid.to_numpy(),
             dx=float(lb.dx), dt=float(lb.dt))
    print("FINAL " + " ".join("%s=%.6g" % kv for kv in sorted(tot.items())))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "leg3"
    steps = int(sys.argv[2]) if len(sys.argv) > 2 else None
    cfg_path = sys.argv[3] if len(sys.argv) > 3 else r"D:/YZS/lbm_multiphysics/configs/ax_bed850_leg3_coarse_demo.yaml"
    outdir = sys.argv[4] if len(sys.argv) > 4 else r"D:/YZS/lbm_multiphysics/runs/%s" % os.path.splitext(os.path.basename(cfg_path))[0]
    de = int(sys.argv[5]) if len(sys.argv) > 5 else 20000
    run(cfg_path, steps or 177399, outdir, dump_every=de)

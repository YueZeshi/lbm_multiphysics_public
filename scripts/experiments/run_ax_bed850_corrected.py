
import sys, os, json, logging, numpy as np
sys.path.insert(0, r"D:/YZS/lbm_multiphysics/src")
from ruamel.yaml import YAML
from LBM.run.runner import SimulationRunner

def run(cfg_path, steps, outdir, dump_every=20000):
    os.makedirs(outdir, exist_ok=True)
    cfg = YAML().load(open(cfg_path, "r", encoding="utf8"))
    cfg["basic"]["arch"] = "cpu"
    log = logging.getLogger("run")
    runner = SimulationRunner(cfg, log); runner.mode = "production"
    runner._load_all(); runner._load_initial(); lb = runner.lb
    nr, nz = lb.nr, lb.nz
    jb = int(round(0.425 / lb.dx)); jb = min(max(jb,0), nz-1)
    dt = float(lb.dt)
    jc = [int(round(z/lb.dx)) for z in [0.05,0.20,0.425]]
    for s in range(1, steps+1):
        lb.step(); runner._apply_ramps(lb)
        if s % dump_every == 0 or s == steps:
            TS = lb.TS_S.to_numpy(); TF = lb.TF_S.to_numpy()
            rho = lb.rho.to_numpy()
            rec = {"step": s, "time_s": round(s*dt,3)}
            for tag, j in zip(["z05","z20","z425"], jc):
                rec[f"TS_{tag}_axis"] = float(TS[0,j]); rec[f"TS_{tag}_mid"] = float(TS[nr//2,j]); rec[f"TS_{tag}_wall"] = float(TS[nr-1,j])
                rec[f"TF_{tag}_wall"] = float(TF[nr-1,j])
            # species (leg3)
            try:
                wood = lb.sp_FIX_S[0].to_numpy()
                rec["wood_total"] = float(wood.sum())
                if "sp_char" in dir(lb):
                    rec["char_total"] = float(lb.sp_FIX_S[1].to_numpy().sum())
            except Exception:
                pass
            rec["TS_max"] = float(TS.max()); rec["TF_max"] = float(TF.max())
            rec["rho_min"] = float(rho.min()); rec["rho_max"] = float(rho.max())
            print(json.dumps(rec), flush=True)
    np.savez(os.path.join(outdir,"fields_final.npz"),
             TS_S=lb.TS_S.to_numpy(), TF_S=lb.TF_S.to_numpy(), rho=lb.rho.to_numpy(),
             v=lb.v.to_numpy(), solid=lb.solid.to_numpy(), dx=float(lb.dx), dt=float(lb.dt))
    # wood/chart/tar totals
    try:
        print("WOOD_TOTAL", float(lb.sp_FIX_S[0].to_numpy().sum()))
        print("CHAR_TOTAL", float(lb.sp_FIX_S[1].to_numpy().sum()))
        print("TAR_TOTAL", float(lb.sp_S[0].to_numpy().sum()))
        print("SYNGAS_TOTAL", float(lb.sp_S[1].to_numpy().sum()))
    except Exception as e:
        print("no species:", e)

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv)>1 else "leg2"
    steps = int(sys.argv[2]) if len(sys.argv)>2 else None
    leg2 = r"D:/YZS/lbm_multiphysics/configs/ax_bed850_leg2_corrected.yaml"
    leg3 = r"D:/YZS/lbm_multiphysics/configs/ax_bed850_leg3_corrected.yaml"
    if which == "leg2":
        run(leg2, steps or 236000, r"D:/YZS/lbm_multiphysics/runs/ax_bed850_leg2_corrected", dump_every=20000)
    else:
        run(leg3, steps or 236000, r"D:/YZS/lbm_multiphysics/runs/ax_bed850_leg3_corrected", dump_every=20000)

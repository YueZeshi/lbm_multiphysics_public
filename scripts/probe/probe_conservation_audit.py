"""Layered conservation audit for LBM_ax (mass + energy).

Fixtures (all derived from configs/thick_particle_ax.yaml, 16x16, ~4k steps):
  M1  reactions = [R3, R4] only (wood->intermediate->char, all FIX, no
      transport involved): total solid mass must be EXACT.
  M2  reactions = [R1] only (wood->tar, non-FIX product): wood+tar total
      must be conserved (tests the collision-source delivery of dS).
  E2  reactions = [R4] only, exchange off: released R4 heat (sum of
      |dH| over converted mass) must equal the solid thermal energy gain.
"""
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))

import taichi as ti

ti.init(arch=ti.cpu, offline_cache=True)

import numpy as np  # noqa: E402
from ruamel.yaml import YAML  # noqa: E402

REPO = os.path.join(os.path.dirname(__file__), "..", "..")


def load_cfg():
    with open(os.path.join(REPO, "configs", "thick_particle_ax.yaml"),
              encoding="utf8") as f:
        cfg = YAML().load(f)
    cfg["basic"]["arch"] = "cpu"
    return cfg


def run_case(cfg, steps, species, audit_every=400):
    from LBM.config._config_loader import initialize_lbm_solver
    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, __import__("logging").getLogger("audit"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    r = lb.r_field.to_numpy()
    w = 2.0 * np.pi * r * lb.dx * lb.dx * lb.dx  # physical volume per cell
    solid_mask = (lb.solid.to_numpy() > 0.0)
    w_sol = w[:, None] * solid_mask

    def masses():
        out = {}
        nonfix_names = [sp.name for sp in lb.species_objs if not sp.FIX]
        for name, _field, isfix in species:
            if isfix:
                idx = lb._fix_name_idx[name]
                v = lb.sp_FIX_S[idx].to_numpy()
            else:
                idx = nonfix_names.index(name)
                v = lb.sp_S[idx].to_numpy() * lb.rho.to_numpy()
            out[name] = float((v * w_sol).sum())
        return out

    m0 = masses()
    hist = [m0]
    for k in range(1, steps + 1):
        lb.step()
        if k % audit_every == 0:
            hist.append(masses())
    return hist, m0


def show(tag, hist, m0, parts):
    print(f"--- {tag} ---")
    print(f"{'step':>6} " + " ".join(f"{p:>11}" for p in parts) +
          f" {'total':>11} {'drift':>10}")
    for idx, m in enumerate(hist):
        tot = sum(m[p] for p in parts)
        print(f"{idx * 400:6d} " + " ".join(f"{m[p]:11.4e}" for p in parts) +
              f" {tot:11.4e} {tot / sum(m0[p] for p in parts) - 1:+10.3%}")


def M1():
    cfg = load_cfg()
    cfg["chemicalProperties"]["reactions"] = [
        rc for rc in cfg["chemicalProperties"]["reactions"]
        if rc["name"] in ("R3_wood_to_intermediate", "R4_intermediate_to_char")
    ]
    cfg["initialCondition"]["thermal"]["TS"] = 900
    cfg["timeControl"]["steps"] = 4000
    cfg["outputControl"]["log"]["interval"] = 100000
    hist, m0 = run_case(cfg, 4000,
                        [("wood", "wood", True),
                         ("intermediate", "intermediate", True),
                         ("char", "char", True)])
    show("M1 all-FIX chain wood->inter->char (TS0=900K)", hist, m0,
         ["wood", "intermediate", "char"])


def M2():
    cfg = load_cfg()
    cfg["chemicalProperties"]["reactions"] = [
        rc for rc in cfg["chemicalProperties"]["reactions"]
        if rc["name"] == "R1_wood_to_tar"
    ]
    cfg["initialCondition"]["thermal"]["TS"] = 900
    cfg["timeControl"]["steps"] = 4000
    cfg["outputControl"]["log"]["interval"] = 100000
    hist, m0 = run_case(cfg, 4000,
                        [("wood", "wood", True),
                         ("tar", "tar", False)])
    show("M2 wood->tar non-FIX delivery (TS0=900K)", hist, m0, ["wood", "tar"])

    # Radial tar profile: where does the tar H go?
    cfg = load_cfg()
    cfg["chemicalProperties"]["reactions"] = [
        rc for rc in cfg["chemicalProperties"]["reactions"]
        if rc["name"] == "R1_wood_to_tar"
    ]
    cfg["initialCondition"]["thermal"]["TS"] = 900
    from LBM.run.runner import SimulationRunner
    import logging
    runner = SimulationRunner(cfg, logging.getLogger("audit"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    r = lb.r_field.to_numpy()
    w = 2.0 * np.pi * r * lb.dx * lb.dx * lb.dx
    print("--- M2 radial tar mass profile (kg per ring, sum z) ---")
    print(f"{'step':>6} " + " ".join(f"i={i:<2}" for i in range(8)) +
          f" {'sum':>11}")
    for k in range(0, 4001):
        lb.step()
        if k % 800 == 0:
            tar = lb.sp_S[
                [sp.name for sp in lb.species_objs if not sp.FIX].index("tar")
            ].to_numpy() * lb.rho.to_numpy()
            prof = (tar * w[:, None]).sum(axis=1)
            print(f"{k:6d} " + " ".join(f"{v:.1e}" for v in prof[:8]) +
                  f" {prof.sum():11.4e}")


def E2():
    cfg = load_cfg()
    cfg["chemicalProperties"]["reactions"] = [
        rc for rc in cfg["chemicalProperties"]["reactions"]
        if rc["name"] == "R4_intermediate_to_char"
    ]
    cfg["initialCondition"]["solid"]["particle"]["exchangeCoef"] = 0
    # Preheat the solid so R4 runs: TS = 900 K everywhere solid
    cfg["initialCondition"]["thermal"]["TS"] = 900
    # Seed the R4 reactant
    cfg["initialCondition"]["chemical"]["intermediate"] = {
        "zone": "wood_particle", "value": 240
    }
    cfg["timeControl"]["steps"] = 4000
    cfg["outputControl"]["log"]["interval"] = 100000
    from LBM.config._config_loader import initialize_lbm_solver
    from LBM.run.runner import SimulationRunner
    runner = SimulationRunner(cfg, __import__("logging").getLogger("audit"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    r = lb.r_field.to_numpy()
    w = 2.0 * np.pi * r * lb.dx * lb.dx * lb.dx
    solid_mask = (lb.solid.to_numpy() > 0.0)
    w_sol = w[:, None] * solid_mask

    def energy():
        ts = lb.TS_S.to_numpy()
        rhos = lb.rhos.to_numpy()
        cp = 1500.0
        t_phys = 300.0 + ts * (2000.0 - 300.0)
        return float((cp * rhos * t_phys * w_sol).sum())

    def inter_mass():
        v = lb.sp_FIX_S[1].to_numpy() if lb.sp_FIX_S else None
        # intermediate index: resolve by name via lb._fix_name_idx if present
        idx = lb._fix_name_idx.get("intermediate", None)
        v = lb.sp_FIX_S[idx].to_numpy()
        return float((v * w_sol).sum())

    e0 = energy()
    i0 = inter_mass()
    hist = [(e0, i0)]
    for k in range(1, 4001):
        lb.step()
        if k % 400 == 0:
            hist.append((energy(), inter_mass()))
    print("--- E2 R4-only, exchange off: energy vs released heat ---")
    print(f"{'step':>6} {'E_thermal':>13} {'dE':>12} {'inter_m':>12} "
          f"{'released':>13} {'balance':>10}")
    for idx, (e, im) in enumerate(hist):
        released = (i0 - im) * 300000.0
        dE = e - e0
        bal = dE / released if released > 0 else float("nan")
        print(f"{idx * 400:6d} {e:13.4f} {dE:12.4f} {im:12.4e} "
              f"{released:13.4f} {bal:+10.4f}")


def M3():
    """Pure transport conservation: tar blob, NO reactions.

    If sum(H_tar) drifts under radial gradients, the r-ratio streaming
    (H_dst = H_src*r_dst/r_src) is the mass creator — not the reactions.
    """
    cfg = load_cfg()
    cfg["chemicalProperties"]["reactions"] = []
    cfg["initialCondition"]["thermal"]["TS"] = 900
    cfg["initialCondition"]["chemical"]["tar"] = {
        "zone": "wood_particle", "value": 240
    }
    from LBM.run.runner import SimulationRunner
    import logging
    runner = SimulationRunner(cfg, logging.getLogger("audit"))
    runner._load_all()
    lb = runner.lb
    runner._load_initial()
    lb.init_simulation()
    r = lb.r_field.to_numpy()
    w = (2.0 * np.pi * r * lb.dx ** 3)[:, None]
    idx = [sp.name for sp in lb.species_objs if not sp.FIX].index("tar")

    def sums():
        # mass from the recovered field AND the raw distribution sum
        phi = lb.sp_S[idx].to_numpy() * lb.rho.to_numpy()
        mass = float((phi * w).sum())
        hsum = 0.0
        for q in range(5):
            hsum += float(lb.sp_g_comp[idx][q].to_numpy().sum())
        return mass, hsum, float((phi * w * solid_mask(lb)).sum())

    def solid_mask(lb):
        return (lb.solid.to_numpy() > 0.0).astype(float)

    m0, h0, mp0 = sums()
    print(f"--- M3 pure transport (no reactions): tar blob ---")
    print(f"{'step':>6} {'mass':>12} {'mass/m0-1':>11} {'sumH':>12} "
          f"{'sumH/h0-1':>11} {'in-particle':>12}")
    print(f"{0:6d} {m0:12.4e} {0.0:11.4%} {h0:12.4e} {0.0:11.4%} {mp0:12.4e}")
    for k in range(1, 3001):
        lb.step()
        if k % 500 == 0:
            m, h, mp = sums()
            print(f"{k:6d} {m:12.4e} {m / m0 - 1:11.4%} {h:12.4e} "
                  f"{h / h0 - 1:11.4%} {mp:12.4e}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("M1", "all"):
        M1()
    if which in ("M2", "all"):
        M2()
    if which in ("M3", "all"):
        M3()
    if which in ("E2", "all"):
        E2()

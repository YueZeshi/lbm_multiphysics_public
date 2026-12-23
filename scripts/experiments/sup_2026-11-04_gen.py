"""Generate the supplementary-experiment configs for the CF paper.

Base cases are the published campaign configs park3_ax3r_2026-10-30/T{633,736}_p3.yaml.
Every case keeps the production numerics except the single knob under test.

Outputs land in configs/sup_2026-11-04/ and write to runs/sup_2026-11-04/<name>/.
"""
import copy
import pathlib

import yaml

ROOT = pathlib.Path(__file__).resolve().parents[2]
CFG = ROOT / "configs"
BASE = CFG / "park3_ax3r_2026-10-30"
OUT = CFG / "sup_2026-11-04"
RUNS = "runs/sup_2026-11-04"


def load(t_kelvin: int) -> dict:
    with open(BASE / f"T{t_kelvin}_p3.yaml", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def tag(cfg: dict, name: str) -> dict:
    """Point every output of the case at runs/sup_2026-11-04/<name>."""
    cfg = copy.deepcopy(cfg)
    cfg["basic"]["name"] = name
    oc = cfg["outputControl"]
    for key, path_key in (("vtk", "path"), ("checkpoint", "path"), ("snapshot", "path")):
        if key in oc:
            oc[key]["interval"] = 1000000000
            oc[key][path_key] = f"{RUNS}/{key}_{name}"
    if "log" in oc:
        oc["log"]["interval"] = 2000
    cfg["sampling"]["output_dir"] = f"{RUNS}/{name}"
    return cfg


def write(cfg: dict, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / f"{name}.yaml", "w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
    print("wrote", f"configs/sup_2026-11-04/{name}.yaml")


def scale_cp(cfg: dict, factor: float) -> None:
    """Scale cp and h of the gas by scaling NASA7 a1..a6 (a7 is entropy)."""
    data = cfg["thermalPropertiesFluid"]["capacity"]["data"]
    for block in data:
        for i in range(6):
            block[i] *= factor


def main() -> None:
    # E1: grid and time-step refinement, nu_lu = nu*DT/DX^2 held fixed.
    for t in (633, 736):
        base = load(t)
        for label, dx, dt in (("a", 0.002, 0.010), ("c", 0.0005, 0.000625)):
            cfg = tag(base, f"e1{label}_{t}")
            cfg["spaceControl"]["DX"] = dx
            cfg["timeControl"]["DT"] = dt
            write(cfg, f"e1{label}_{t}")
        write(tag(base, f"e1b_{t}"), f"e1b_{t}")

    base736 = load(736)

    # E2: band shape at fixed absorbed fraction G_p = 0.237 per pass.
    # beta_b * L_b is held at 0.2708 (=-ln(1-0.237)).
    for name, thick in (("e2_band0p75", 0.75e-3), ("e2_band3p0", 3.0e-3)):
        cfg = tag(base736, name)
        cfg["radiationProperties"]["bandThickness"] = thick
        cfg["radiationProperties"]["bandAbsorption"] = 0.2708 / thick
        write(cfg, name)
    for name, passes in (("e2_passes1", 1), ("e2_passes5", 5)):
        cfg = tag(base736, name)
        cfg["radiationProperties"]["bandPasses"] = passes
        write(cfg, name)
    for name, book in (("e2_bookuniform", "uniform"), ("e2_booksurface", "surface")):
        cfg = tag(base736, name)
        cfg["radiationProperties"]["bandEnergyBook"] = book
        write(cfg, name)

    # E3: volatile property sensitivity (tar and syngas only, N2 unchanged).
    for name, mm in (("e3_molemass100", 100.0), ("e3_molemass200", 200.0)):
        cfg = tag(base736, name)
        for sp in ("tar", "syngas"):
            cfg["chemicalProperties"]["species"][sp]["molemass"] = mm
        write(cfg, name)
    cfg = tag(base736, "e3_diffusivity_div5")
    for sp in ("tar", "syngas"):
        cfg["chemicalProperties"]["species"][sp]["diffusitivity"]["value"] /= 5.0
    write(cfg, "e3_diffusivity_div5")
    for name, factor in (("e3_cp_hi", 1.2), ("e3_cp_lo", 0.8)):
        cfg = tag(base736, name)
        scale_cp(cfg, factor)
        write(cfg, name)

    # E4: particle size and initial porosity.
    for name, radius in (("e4_radius10", 0.010), ("e4_radius16", 0.016)):
        cfg = tag(base736, name)
        cfg["geometry"]["wood_particle"]["radius"] = radius
        for item in cfg["sampling"]["items"]:
            if item.get("name") == "TS_surface":
                item["location"] = [0.0, 0.15 + radius - 0.0007]
        write(cfg, name)
    for name, eps in (("e4_porosity03", 0.3), ("e4_porosity05", 0.5)):
        cfg = tag(base736, name)
        cfg["initialCondition"]["solid"]["particle"]["porosity"] = eps
        write(cfg, name)


if __name__ == "__main__":
    main()

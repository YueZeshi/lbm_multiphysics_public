"""Role: sweep the Darcy coefficient (`initialCondition.solid.particle.darcy`,
SI m^-2) of the T736 darcy-high leg over three arms -- one full run per arm.

Callers: ``
(the report these arms produced).  The script used to live in `_tmp/`, which is
gitignored, so the report could not be re-derived from a clean checkout
(AGENTS R68); it now lives here, next to the analysis script that reads its
checkpoints.

The sweep: Darcy-beta sensitivity sweep for the T736 leg (dt=5e-3, darcy-high lane).

Varies ONLY `initialCondition.solid.particle.darcy` (SI m^-2; the setter
converts to the lattice coefficient via dx**2). Everything else (dt,
endTime=220 s, sampling/checkpoint cadence, chemistry, pressureEvolution /
gasState, arch) is identical across arms.

Usage:  .venv/Scripts/python.exe scripts/experiments/ax_dh_beta_sweep.py [beta ...]
"""
import re
import sys
import logging
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

from LBM.config import load_config
from LBM.app import run_case

ROOT = Path(__file__).resolve().parents[2]  # repo root: scripts/experiments/<file>.py
BASE = ROOT / "configs/park_macro_ax_m3_T736_asphere_dry_ofgeom_h300_kt_ngs_dh.yaml"
TMP = ROOT / "_tmp"
BETAS = [2.5e6, 2.5e8, 2.5e10]


def tag_of(beta: float) -> str:
    return f"b{beta:.1e}".replace(".0e", "e").replace("+", "")


def build(beta: float) -> Path:
    tag = tag_of(beta)
    text = BASE.read_text(encoding="utf-8")
    text = text.replace("endTime: 800.0", "endTime: 220.0")
    text = text.replace("darcy: 2.5e6", "darcy: %g" % beta)
    text = text.replace("axT736_ngs_dh", "axT736_dh_sw_%s" % tag)
    text = text.replace(
        "    interval: 50.0\n    path: runs/ckpt_axT736_dh_sw_%s" % tag,
        "    interval: 20.0\n    path: runs/ckpt_axT736_dh_sw_%s" % tag,
    )
    p = TMP / ("sweep_dh_%s.yaml" % tag)
    p.write_text(text, encoding="utf-8")
    return p


def main(argv):
    betas = [float(a) for a in argv[1:]] or BETAS
    for beta in betas:
        tag = tag_of(beta)
        log = ROOT / "runs" / ("sweep_dh_%s.log" % tag)
        logger = logging.getLogger("sweep-%s" % tag)
        logger.setLevel(logging.INFO)
        logger.handlers.clear()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        fh = logging.FileHandler(log, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)

        path = build(beta)
        cfg = load_config(str(path))
        txt = path.read_text(encoding="utf-8")
        dx = float(re.search(r"DX:\s*([0-9.eE+-]+)", txt).group(1))
        dt = float(re.search(r"DT:\s*([0-9.eE+-]+)", txt).group(1))
        end = float(re.search(r"endTime:\s*([0-9.eE+-]+)", txt).group(1))
        logger.info(
            "===== ARM beta=%g m^-2 (beta_LU=%g) endTime=%s dt=%s"
            % (beta, beta * dx * dx, end, dt)
        )
        run_case(cfg, mode="production", logger=logger)
        logger.info("===== ARM beta=%g DONE" % beta)


if __name__ == "__main__":
    main(sys.argv)

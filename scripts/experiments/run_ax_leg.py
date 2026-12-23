"""Production run of one ax macro-TGA leg (promoted from _tmp/run_leg.py).

Usage: python scripts/experiments/run_ax_leg.py <config> <log>

Kept in scripts/experiments/ because the T-scan legs it drives are referenced by
tests/docs/experiments/; a runner living in _tmp/ would vanish on cleanup (R06).
"""
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, ".")

from LBM.app import run_case
from LBM.config import load_config

ROOT = Path(__file__).resolve().parents[2]
CONFIG = sys.argv[1]
LOG = ROOT / sys.argv[2]

LOG.parent.mkdir(parents=True, exist_ok=True)
logger = logging.getLogger("leg")
logger.setLevel(logging.INFO)
logger.handlers.clear()
fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
fh = logging.FileHandler(LOG, mode="w", encoding="utf-8")
fh.setFormatter(fmt)
sh = logging.StreamHandler(sys.stdout)
sh.setFormatter(fmt)
logger.addHandler(fh)
logger.addHandler(sh)

logger.info("loading %s", CONFIG)
cfg = load_config(CONFIG)
t0 = time.time()
lb = run_case(cfg, mode="production", logger=logger)
el = time.time() - t0
logger.info("DONE in %.1f s (%.2f h)", el, el / 3600.0)

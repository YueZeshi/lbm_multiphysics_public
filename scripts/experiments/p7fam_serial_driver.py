# -*- coding: utf-8 -*-
"""Serial driver for the six-temperature P7 family: verify + production per leg.

Chained: any leg whose verify fails stops the chain (per campaign discipline).
Logs: _tmp/p7fam_T<lvl>.log ; progress lines carry __LBM_PROGRESS__.
"""
import subprocess
import time
from pathlib import Path

ROOT = Path(r"D:\yzs\lbm")
LEVELS = [633, 688, 736, 783, 831, 879]
PY = ROOT / ".venv" / "Scripts" / "python.exe"

results = {}
for lvl in LEVELS:
    cfg = ROOT / "configs" / f"park_macro_ax_m3_T{lvl}_asphere_dry_ofgeom_h300_kt_p7fam.yaml"
    log = ROOT / "_tmp" / f"p7fam_T{lvl}.log"

    print(f"=== T{lvl}: verify ===", flush=True)
    with open(log, "w", encoding="utf-8") as fh:
        r = subprocess.run([str(PY), "-X", "utf8", "-m", "cli", "-c", str(cfg),
                            "--verify"], stdout=fh, stderr=subprocess.STDOUT)
    vtxt = log.read_text(encoding="utf-8", errors="replace")
    if "PASS" not in vtxt:
        print(f"T{lvl} verify FAILED -- stop chain", flush=True)
        results[lvl] = "verify-fail"
        break
    print(f"=== T{lvl}: production ===", flush=True)
    t0 = time.time()
    with open(log, "a", encoding="utf-8") as fh:
        r = subprocess.run([str(PY), "-X", "utf8", "-m", "cli", "-c", str(cfg)],
                           stdout=fh, stderr=subprocess.STDOUT)
    dt = time.time() - t0
    tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:]
    ok = r.returncode == 0
    results[lvl] = f"{'OK' if ok else 'FAIL'} in {dt/60:.1f} min; tail: {tail}"
    print(results[lvl], flush=True)
    if not ok:
        print(f"T{lvl} production FAILED -- stop chain", flush=True)
        break

print("=== chain summary ===")
for k, v in results.items():
    print(f"T{k}: {v}")

"""Prepare an instrumented copy of the axial LBM solver for closure experiments.

The instrumented copy adds only Taichi clamp counters; physics is unchanged.
It is written under _tmp/ and must not be committed. Reproduction scripts that
import the instrumented solver should call this first.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SRC = ROOT / "src" / "LBM"
DEFAULT_DST = ROOT / "_tmp" / "instrumented_pkg"

HEADER_ANCHOR = """# The Eucken kappa needs the flow worker's `_eucken_dynamic_mu`; species
# records live on the solver, so the arithmetic is shared, not copied (R13/R19).
"""
HEADER_ADD = """# ---- Bessel closure experiment instrumentation (TEMP COPY ONLY, 2026-12-03) ----
clamp_fused_count = None
clamp_substep_count = None


def init_clamp_counters():
    global clamp_fused_count, clamp_substep_count
    clamp_fused_count = ti.field(ti.i32, shape=())
    clamp_substep_count = ti.field(ti.i32, shape=())


def reset_clamp_counters():
    clamp_fused_count[None] = 0
    clamp_substep_count[None] = 0


def get_clamp_counters():
    return int(clamp_fused_count[None]), int(clamp_substep_count[None])


"""

GUARD_SITES = [
    (
        """                            # delta∈[-H0,H3]；未守卫 min/max 会折到 -H0 并翻转符号（实测
                            # -158.7 K/20 步，守卫 +10.3 K）。单格 sum(H) 不变，逐链不守恒。
                            if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                delta = ti.min(delta, H_collided[3])
                                delta = ti.max(delta, -H_collided[0])
""",
        """                            # delta∈[-H0,H3]；未守卫 min/max 会折到 -H0 并翻转符号（实测
                            # -158.7 K/20 步，守卫 +10.3 K）。单格 sum(H) 不变，逐链不守恒。
                            raw_delta = delta
                            if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                delta = ti.min(delta, H_collided[3])
                                delta = ti.max(delta, -H_collided[0])
                                if delta != raw_delta:
                                    clamp_fused_count[None] += 1
""",
    ),
    (
        """                                    # Positivity guard (see the TF site): TS keeps
                                    # negative H, so it is the field the guard was found on.
                                    if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                        delta = ti.min(delta, H_collided[3])
                                        delta = ti.max(delta, -H_collided[0])
""",
        """                                    # Positivity guard (see the TF site): TS keeps
                                    # negative H, so it is the field the guard was found on.
                                    raw_delta = delta
                                    if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                        delta = ti.min(delta, H_collided[3])
                                        delta = ti.max(delta, -H_collided[0])
                                        if delta != raw_delta:
                                            clamp_fused_count[None] += 1
""",
    ),
    (
        """                                        # Same guard as the TF/TS sites: species fold to
                                        # non-negative, so this is written for uniformity.
                                        if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                            delta = ti.min(delta, H_collided[3])
                                            delta = ti.max(delta, -H_collided[0])
""",
        """                                        # Same guard as the TF/TS sites: species fold to
                                        # non-negative, so this is written for uniformity.
                                        raw_delta = delta
                                        if H_collided[3] >= 0.0 and H_collided[0] >= 0.0:
                                            delta = ti.min(delta, H_collided[3])
                                            delta = ti.max(delta, -H_collided[0])
                                            if delta != raw_delta:
                                                clamp_fused_count[None] += 1
""",
    ),
]

SUBSTEP_SITES = [
    (
        """                if dH_tf < -pool_tf:
                    dH_tf = -pool_tf
                self.LBM._scalar_substep_dH_TF[i, j] = dH_tf
""",
        """                if dH_tf < -pool_tf:
                    dH_tf = -pool_tf
                    clamp_substep_count[None] += 1
                self.LBM._scalar_substep_dH_TF[i, j] = dH_tf
""",
    ),
    (
        """                if dH_ts < -pool_ts:
                    dH_ts = -pool_ts
                self.LBM._scalar_substep_dH_TS[i, j] = dH_ts
""",
        """                if dH_ts < -pool_ts:
                    dH_ts = -pool_ts
                    clamp_substep_count[None] += 1
                self.LBM._scalar_substep_dH_TS[i, j] = dH_ts
""",
    ),
    (
        """                    if dH_sp < -pool_sp:
                        dH_sp = -pool_sp
                    ti.static(self.LBM._sp_substep_dH[sp_idx])[i, j] = dH_sp
""",
        """                    if dH_sp < -pool_sp:
                        dH_sp = -pool_sp
                        clamp_substep_count[None] += 1
                    ti.static(self.LBM._sp_substep_dH[sp_idx])[i, j] = dH_sp
""",
    ),
]


def patch_text(text):
    if text.count(HEADER_ANCHOR) != 1:
        raise RuntimeError("header anchor not unique")
    text = text.replace(HEADER_ANCHOR, HEADER_ADD + HEADER_ANCHOR)
    for old, new in GUARD_SITES + SUBSTEP_SITES:
        if text.count(old) != 1:
            raise RuntimeError("patch anchor not unique or missing: " + repr(old[:60]))
        text = text.replace(old, new)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, default=DEFAULT_SRC)
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = ap.parse_args()
    src = args.src.resolve()
    dst = args.dst.resolve()
    if not (src / "LBM_ax" / "_step_sources.py").is_file():
        raise SystemExit("source not found")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst / "LBM", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    target = dst / "LBM" / "LBM_ax" / "_step_sources.py"
    before = target.read_text(encoding="utf-8")
    after = patch_text(before)
    target.write_text(after, encoding="utf-8", newline=chr(10))
    digest = hashlib.sha256(after.encode("utf-8")).hexdigest()
    print("instrumented copy: " + str(dst))
    print("_step_sources.py sha256: " + digest)
    print("patched sites: " + str(len(GUARD_SITES) + len(SUBSTEP_SITES)) + " + header")


if __name__ == "__main__":
    main()
"""Role: run one long CLI leg in thermally-safe segments, resuming from checkpoints.

Callers: campaign experiments whose single pass outlasts the GPU thermal budget
(`src/LBM/run/thermal_guard.py` blocks at 83 C and there is no config key to raise it).

Why this exists: on a laptop GPU a 1.6 M-cell 3D pyrolysis leg reaches 83 C after ~25 min
(~20 s of physical time), so a 150 s leg needs ~8 segments. Segmentation is only safe if
"resume from checkpoint" reproduces the single-run trajectory; that is what the slow gate
`tests/core/test_restart_continuity_3d.py::test_restart_rebuilds_bc_profiles_and_rhos_ref`
and README 8.92 pin (the 2026-11-21 fix: rebuild the BC profiles and restore `rhos_ref`).

Usage:
    python scripts/experiments/run_segmented.py --config _tmp/leg.yaml \
        --samples runs/foo/T783 --ckpt runs/foo/ckpt --log _tmp/leg_seg.log
    python scripts/experiments/run_segmented.py --config _tmp/leg.yaml \
        --samples runs/foo/T783 --ckpt runs/foo/ckpt --log /dev/null --dedupe-only

exit 0 = the leg reached endTime; 1 = a segment died without a checkpoint to resume from;
2 = NO TEETH (checkpoint dir unusable, no `timeControl.DT`, or the GPU never cooled);
3 = NO TEETH (two consecutive segments advanced no physical time).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CLI = REPO / "src" / "cli.py"


def gpu_state():
    """Return (temp_c, util_pct, power_w) or None when nvidia-smi cannot answer.

    `power_w` is None when the query field is unsupported (older drivers); the
    cooling gate treats a missing power draw as "no evidence", never as zero.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi",
             "--query-gpu=temperature.gpu,utilization.gpu,power.draw",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    line = out.stdout.strip().splitlines()[0] if out.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 2:
        return None
    try:
        temp, util = float(parts[0]), float(parts[1])
    except ValueError:
        return None
    power = None
    if len(parts) >= 3:
        try:
            power = float(parts[2])
        except ValueError:
            power = None
    return temp, util, power


FRAME_RE = re.compile(r"step_\d+\.npz$")


def archive_is_complete(path: Path) -> bool:
    """True when every zip member fits inside the file (O(1), no array reads).

    A thermal stop can land mid-write: the archive keeps a readable `tLattice`
    header while its last arrays are cut off, so a header check alone still
    resumes NaN.  The central directory offset and the member extents give the
    same verdict without touching 645 MB of payload.
    """
    import zipfile

    try:
        with zipfile.ZipFile(path) as zf:
            infos = zf.infolist()
            if not infos:
                return False
            end = max(
                info.header_offset + 30 + len(info.filename) + len(info.extra)
                + info.compress_size
                for info in infos
            )
            return end <= zf.start_dir <= path.stat().st_size
    except (OSError, ValueError, zipfile.BadZipFile):
        return False


def latest_ckpt(ckpt_dir: Path):
    """Newest complete frame, ignoring half-written temps and torn archives.

    Only `step_<digits>.npz` counts.  `step_0002000.npz.tmp.npz` matches
    `glob("step_*.npz")` and sorts AFTER the real frame, so on 2026-11-24 a
    campaign resumed from the truncated temp file and then deleted the good
    frame as "old" -- the .tmp rule below is what stops that from repeating.
    """
    for path in sorted(ckpt_dir.glob("step_*.npz"), reverse=True):
        if not FRAME_RE.search(path.name):
            print(f"skipping partial checkpoint {path.name}", flush=True)
            continue
        if not archive_is_complete(path):
            print(f"skipping torn checkpoint {path.name}", flush=True)
            continue
        if ckpt_step(path) is not None:
            return path
        print(f"skipping unreadable checkpoint {path.name}", flush=True)
    return None


def purge_partial_frames(ckpt_dir: Path) -> int:
    """Delete `*.tmp.npz` leftovers so they cannot be resumed or kept as newest."""
    dropped = 0
    for path in sorted(ckpt_dir.glob("*.tmp.npz")):
        print(f"removing partial checkpoint {path.name}", flush=True)
        path.unlink()
        dropped += 1
    return dropped


def ckpt_step(path: Path):
    """Lattice step stored in the checkpoint (only `tLattice` is unzipped).

    Returns LATTICE STEPS, not seconds. Multiply by `dt` before comparing with a
    sampler CSV, whose first column is physical seconds -- comparing steps to
    seconds silently keeps every row (step 7200 > 19 s), which is how a resume
    used to double-book its overlap.
    """
    try:
        with np.load(path) as d:
            if "tLattice" not in d.files:
                return None
            return float(np.asarray(d["tLattice"]).reshape(-1)[0])
    except (OSError, ValueError):
        return None


def dt_from_config(config: Path) -> float:
    """`timeControl.DT` of the leg config, so steps can be read as seconds."""
    import yaml

    data = yaml.safe_load(config.read_text(encoding="utf-8"))
    try:
        return float(data["timeControl"]["DT"])
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"NO TEETH: cannot read timeControl.DT from {config}: {exc}")


def truncate_samples(samples: Path, t_keep: float) -> int:
    """Drop sampler rows past ``t_keep`` so a resumed segment does not double-book."""
    dropped = 0
    for csv in sorted(samples.glob("*.csv")):
        lines = csv.read_text(encoding="utf-8").splitlines()
        head = [ln for ln in lines[:2] if ln.strip()]
        rows = []
        for ln in lines[2:]:
            if not ln.strip():
                continue
            try:
                t = float(ln.split(",")[0])
            except ValueError:
                continue
            if t <= t_keep + 1e-9:
                rows.append(ln)
            else:
                dropped += 1
        csv.write_text("\n".join(head + rows) + "\n", encoding="utf-8")
    return dropped


def dedupe_samples(samples: Path) -> int:
    """Keep the last row per sample time; drop the rest and re-sort by time.

    A resumed segment re-emits the rows between the checkpoint and the stop, so
    the CSV carries duplicate times. Every consumer reads the latest row per
    time, but a duplicated ledger is still a ledger with two answers.
    """
    removed = 0
    for csv in sorted(samples.glob("*.csv")):
        lines = csv.read_text(encoding="utf-8").splitlines()
        head = [ln for ln in lines[:2] if ln.strip()]
        keep = {}
        for ln in lines[2:]:
            if not ln.strip():
                continue
            try:
                t = float(ln.split(",")[0])
            except ValueError:
                continue
            if t in keep:
                removed += 1
            keep[t] = ln
        csv.write_text("\n".join(head + [keep[k] for k in sorted(keep)]) + "\n", encoding="utf-8")
    return removed


def cooling_state(st, target: float, util_max: float,
                  power_max: float = 25.0):
    """Split a nvidia-smi sample into (cool, idle) predicates.

    Missing power draw is *no evidence*, never zero: an old driver must not be
    able to open the idle gate on its own.
    """
    temp, util, power = st
    cool = temp <= target
    idle = util <= util_max or (power is not None and power <= power_max)
    return cool, idle


def wait_for_cool(target: float, util_max: float, timeout_s: float,
                  power_max: float = 25.0) -> bool:
    """Wait until the die is cool AND nothing is still loading it.

    WDDM reports 20-40 % utilization.gpu on an idle desktop (compositor and
    browser), so a bare util gate can never open on this machine: the leg parks
    in cooling until --cool-timeout and then exits NO TEETH.  The gate therefore
    also accepts a low power draw as evidence of idleness, and shouts once when
    the temperature alone would already have been enough.
    """
    deadline = time.time() + timeout_s
    quiet = 0
    blocked_since = None
    warned = False
    while time.time() < deadline:
        st = gpu_state()
        if st is None:
            quiet = 0
            time.sleep(30.0)
            continue
        temp, util, power = st
        cool, idle = cooling_state(st, target, util_max, power_max)
        if cool and idle:
            quiet += 1
            if quiet >= 2:
                return True
        else:
            quiet = 0
            if cool and not idle:
                if blocked_since is None:
                    blocked_since = time.time()
                elif not warned and time.time() - blocked_since > 120.0:
                    power_txt = "unknown" if power is None else f"{power:.0f} W"
                    print(
                        f"WARNING: die is cool ({temp:.0f} C <= {target:.0f} C) "
                        f"but util {util:.0f} % > {util_max:.0f} % and power "
                        f"{power_txt} > {power_max:.0f} W; a desktop compositor "
                        "can hold util at 20-40 %, so the util gate alone would "
                        "never open (pass --cool-util 45 to ignore it)",
                        flush=True,
                    )
                    warned = True
            else:
                blocked_since = None
        time.sleep(30.0)
    return False


def decode_log(path: Path) -> str:
    """PowerShell redirection writes UTF-16, python subprocess writes the console codec."""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16", errors="ignore")
    for enc in ("utf-8", "gbk"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def main(argv=None):
    ap = argparse.ArgumentParser(description="run a long leg in thermal-safe segments")
    ap.add_argument("--config", required=True)
    ap.add_argument("--samples", required=True, help="sampler case dir, e.g. runs/foo/T783")
    ap.add_argument("--ckpt", required=True, help="checkpoint dir written by the config")
    ap.add_argument("--log", required=True)
    ap.add_argument("--max-segments", type=int, default=16)
    ap.add_argument("--cool-temp", type=float, default=62.0)
    ap.add_argument("--cool-util", type=float, default=5.0)
    ap.add_argument("--cool-timeout", type=float, default=1800.0)
    ap.add_argument("--dt", type=float, default=None,
                    help="override timeControl.DT (default: read it from --config)")
    ap.add_argument("--dedupe-only", action="store_true",
                    help="do not run; just collapse duplicate sample times and exit")
    args = ap.parse_args(argv)

    cfg = Path(args.config)
    samples = Path(args.samples)
    ckpt_dir = Path(args.ckpt)
    log = Path(args.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    purge_partial_frames(ckpt_dir)
    dt = args.dt if args.dt else dt_from_config(cfg)

    if args.dedupe_only:
        print(f"deduped {dedupe_samples(samples)} rows", flush=True)
        return 0

    stall = 0
    for seg in range(1, args.max_segments + 1):
        last = latest_ckpt(ckpt_dir)
        prev_step = -1.0
        cmd = [sys.executable, str(CLI), "-c", str(cfg)]
        if last is not None:
            prev_step = ckpt_step(last)
            if prev_step is None:
                print(f"NO TEETH: {last.name} has no tLattice")
                return 2
            dropped = truncate_samples(samples, prev_step * dt)
            print(f"segment {seg}: resume {last.name} step={prev_step:.0f} "
                  f"t={prev_step * dt:.4f} s, dropped {dropped} rows", flush=True)
            cmd += ["--restart", "auto"]
        else:
            print(f"segment {seg}: fresh start", flush=True)
        with log.open("ab") as fh:
            proc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT)
        text = decode_log(log)[-20000:]
        if "LBM finished." in text:
            print(f"leg finished; deduped {dedupe_samples(samples)} rows", flush=True)
            return 0
        newest = latest_ckpt(ckpt_dir)
        if newest is None:
            print(f"segment {seg} rc={proc.returncode} wrote no checkpoint; cannot resume",
                  flush=True)
            return 1
        new_step = ckpt_step(newest)
        if new_step is None or new_step <= prev_step:
            stall += 1
            print(f"segment {seg} rc={proc.returncode} advanced nothing "
                  f"(step {prev_step:.0f} -> {new_step}); stall {stall}/2", flush=True)
            if stall >= 2:
                print("NO TEETH: two consecutive segments advanced no physical time; "
                      "the leg is not running (check preflight / thermal BLOCK)", flush=True)
                return 3
        else:
            stall = 0
        stopped_by = "thermal" if "thermal watchdog" in text else "crash"
        print(f"segment {seg} rc={proc.returncode} stopped_by={stopped_by}; cooling", flush=True)
        if not wait_for_cool(args.cool_temp, args.cool_util, args.cool_timeout):
            print("NO TEETH: GPU never cooled within the wait budget", flush=True)
            return 2
        frames = [p for p in sorted(ckpt_dir.glob("step_*.npz"))
                  if FRAME_RE.search(p.name)]
        for old in frames[:-1]:
            old.unlink()
    print("segment budget exhausted", flush=True)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

"""A/B: does writing pyroMassSource/pyroMassSourceEnthalpy explicitly move physics?

Runs one config twice -- once as committed (pins written) and once with the pin
lines stripped -- and compares the final checkpoint (every field, SHA256) AND
the sampled series.  A pin that merely freezes today's default must be
bit-identical; anything else falsifies the "physics-neutral" claim.

Two things this instrument refuses to do
----------------------------------------
* **Compare nothing and call it green.**  The first version picked
  ``compare_ax_pyrolysis.yaml``, which has no ``sampling:`` section, compared
  zero series and printed "bit-identical".  A gate that read nothing is a gate
  with teeth missing -- it now raises.
* **Trust the config's own output wiring.**  Both legs get an identical
  ``checkpoint`` + ``sampling`` block injected (species list derived from the
  config), so the comparison does not depend on whether a given case happened to
  sample anything.

Usage
-----
    python scripts/experiments/pin_physics_ab.py configs/compare_ax_pyrolysis.yaml
"""
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PY = str(ROOT / ".venv" / "Scripts" / "python.exe")


def strip_pins(text: str) -> tuple[str, int]:
    kept = [l for l in text.splitlines()
            if not re.match(r"^\s*pyroMassSource(Enthalpy)?\s*:", l)]
    return "\n".join(kept), len(text.splitlines()) - len(kept)


def species_of(text: str) -> list[str]:
    import io

    from ruamel.yaml import YAML
    cfg = YAML(typ="safe").load(io.StringIO(text))
    sp = ((cfg.get("chemicalProperties") or {}).get("species") or {})
    return list(sp.keys())


def inject(path_in: Path, path_out: Path, tag: str) -> None:
    """Identical checkpoint + sampling wiring in both legs.

    Done with a ruamel round-trip, which is safe HERE because these are
    throwaway _tmp copies -- the repo files are never re-serialised.
    """
    from ruamel.yaml import YAML
    cfg = YAML().load(path_in.read_text(encoding="utf-8"))

    oc = cfg.setdefault("outputControl", {})
    ck = oc.setdefault("checkpoint", {})
    ck["enabled"] = True
    # Fire at the LAST step.  `interval` is in seconds -> ckpt_steps =
    # int(interval/dt); with a huge interval the `tLattice % ckpt_steps == 0`
    # test only passes at step 0, so the digest would compare the initial state
    # -- identical by construction, i.e. a vacuous witness.  Using endTime puts
    # the single frame at the end of the run.
    end = float((cfg.get("timeControl") or {}).get("endTime", 1.0))
    ck["interval"] = end
    ck["path"] = f"_tmp/ckpt_pinab_{tag}"
    oc.setdefault("snapshot", {})["interval"] = 100000000

    names = list(((cfg.get("chemicalProperties") or {}).get("species") or {}).keys())
    if not names:
        raise SystemExit("config declares no species -- nothing to sample")
    smp = cfg.setdefault("sampling", {})
    smp["output_dir"] = f"_tmp/samp_pinab_{tag}"
    smp["interval"] = 0.02
    smp["clear"] = True
    smp["items"] = [{"type": "global_integral", "field": f"{n}.S"} for n in names]

    with path_out.open("w", encoding="utf-8") as fh:
        YAML().dump(cfg, fh)


def run(cfg: Path, tag: str) -> tuple[Path | None, Path | None]:
    env = dict(os.environ)
    env.update({"PYTHONPATH": "src", "OMP_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
                "TI_CPU_MULTI_THREAD": "0", "PYTHONIOENCODING": "utf-8"})
    log = ROOT / "_tmp" / f"pinab_{tag}.log"
    with log.open("w", encoding="utf-8", errors="replace") as fh:
        rc = subprocess.call([PY, "-m", "cli", "-c", str(cfg)], cwd=str(ROOT),
                             env=env, stdout=fh, stderr=subprocess.STDOUT)
    if rc != 0:
        print(f"  {tag}: exit {rc} -- see {log}")
        return None, None
    return (ROOT / "_tmp" / f"samp_pinab_{tag}",
            ROOT / "_tmp" / f"ckpt_pinab_{tag}")


def ckpt_digest(d: Path) -> dict:
    files = sorted(d.glob("step_*.npz"))
    if not files:
        return {}
    with np.load(files[-1], allow_pickle=True) as z:
        h = hashlib.sha256()
        n = 0
        for k in sorted(z.files):
            a = z[k]
            n += 1
            h.update(k.encode())
            if a.dtype.kind in "fc":
                a = np.ascontiguousarray(a, dtype=np.float64)
            # metadata keys are strings / small ints; hash their bytes verbatim
            h.update(np.ascontiguousarray(a).tobytes())
    return {"last": files[-1].name, "fields": n, "sha": h.hexdigest()[:16]}


def csv_digest(d: Path) -> dict:
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16]
            for f in sorted(d.glob("*.csv"))}


def main() -> int:
    src = (Path(sys.argv[1]) if len(sys.argv) > 1
           else ROOT / "configs" / "compare_ax_pyrolysis.yaml").resolve()
    raw = src.read_text(encoding="utf-8")
    stripped, n_removed = strip_pins(raw)
    print(f"config {src.relative_to(ROOT)}   pin lines stripped: {n_removed}")

    legs = {}
    for tag, text in (("pinned", raw), ("strip", stripped)):
        tmp_in = ROOT / "_tmp" / f"pinab_{tag}_raw.yaml"
        tmp_in.write_text(text, encoding="utf-8")
        out = ROOT / "_tmp" / f"pinab_{tag}.yaml"
        inject(tmp_in, out, tag)
        legs[tag] = out

    samp, ckpt = {}, {}
    for tag in ("pinned", "strip"):
        samp[tag], ckpt[tag] = run(legs[tag], tag)
    if any(v is None for v in list(samp.values()) + list(ckpt.values())):
        return 1

    ds = {t: csv_digest(samp[t]) for t in samp}
    dc = {t: ckpt_digest(ckpt[t]) for t in ckpt}

    n_series = len(ds["pinned"]) or len(ds["strip"])
    n_fields = dc["pinned"].get("fields", 0)
    print(f"  sampled series : {n_series}")
    print(f"  checkpoint     : {dc['pinned'].get('last')}  "
          f"{n_fields} fields")
    if n_series == 0 or n_fields == 0:
        print("\nVERDICT: INCONCLUSIVE -- the gate read NOTHING. "
              "A green verdict on an empty comparison is the failure mode this "
              "instrument exists to prevent.")
        return 2

    for k in sorted(set(ds["pinned"]) | set(ds["strip"])):
        print(f"    {k:<34s} {ds['pinned'].get(k)}  {ds['strip'].get(k)}  "
              f"{'IDENTICAL' if ds['pinned'].get(k) == ds['strip'].get(k) else 'DRIFTED'}")
    same_csv = ds["pinned"] == ds["strip"]
    same_ck = dc["pinned"]["sha"] == dc["strip"]["sha"]
    print(f"    {'FINAL CHECKPOINT (all fields)':<34s} {dc['pinned']['sha']}  "
          f"{dc['strip']['sha']}  {'IDENTICAL' if same_ck else 'DRIFTED'}")
    ok = same_csv and same_ck
    print("\nVERDICT:", "pins are PHYSICS-NEUTRAL (bit-identical)" if ok
          else "PINS CHANGED THE PHYSICS")
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())

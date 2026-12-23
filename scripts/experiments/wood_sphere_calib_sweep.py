"""Parameter-calibration sweep for the wood-sphere pyrolysis benchmark.

The target is the **experimental** series in docs/comsol/
(`pyrolysis_wood_experimental_data_*.txt` = Park et al. 2010 measurements);
the other docs/comsol files are the COMSOL *model definition* that supplies
the case definition.  We hold NO COMSOL simulation output, so this is an
LBM-vs-experiment calibration, not LBM-vs-COMSOL (corrected).

Patches the four free parameters of that model (hconv, A_is, DH_t, DH_c) --
plus the modeling knobs the solver needs to represent the model's
temperature-dependent solid properties (cp_wood / cp_solid / k_wood /
k_inter / k_char) -- onto one base config, runs the legs (bounded
parallelism), scores each against the experimental data and writes a ranking
table.

Case spec (comma separated key=value):
    name=<leg name>                 (default: derived from the overrides)
    hconv=<W/m2K>                   initialCondition.solid.surfaceH
    A_is=<1/s>                      R3_wood_to_intermediate A
    DH_t=<J/kg>                     R1/R2/R3 deltaH (COMSOL DH_t = DH_g = DH_is)
    DH_c=<J/kg>                     R4_intermediate_to_char deltaH
    cp_wood=<J/kgK>                 solidCp.wood
    cp_solid=<J/kgK>                solidCp.intermediate + solidCp.char
    k_wood=<W/mK>                   solidCond.wood
    k_inter=<W/mK>                  solidCond.intermediate
    k_char=<W/mK>                   solidCond.char
    bulk=<kg/m3>                    initialCondition.solid.rho + wood (dry bulk
                                    density; COMSOL rho_b = (1-eps)*rho_w_init)
    endTime=<s>                     timeControl.endTime

Usage (repo venv, from the repo root):
    .venv/Scripts/python.exe scripts/experiments/wood_sphere_calib_sweep.py \
        --base configs/wood_sphere_ax_calib.yaml \
        --runs data/benchmark/wood_sphere_legs \
        --spec "name=baseline" \
        --spec "name=h20,hconv=20" --spec "name=h1,hconv=1" \
        --jobs 3

Each leg lands in <runs>/<name>/ with its own config.yaml, sampling/, vtks,
run.log, metrics.json and compare.png; sweep_results.csv ranks every leg.
A leg that already has sampling/ is re-scored but not re-run unless --force.
"""
import argparse
import csv
import importlib.util
import json
import os
import re
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_spec = importlib.util.spec_from_file_location(
    "wood_sphere_calib_compare",
    os.path.join(ROOT, "scripts", "experiments", "wood_sphere_calib_compare.py"))
_cmp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_cmp)

CP_KEYS = {"cp_wood": "wood", "cp_solid": ("intermediate", "char")}
K_KEYS = {"k_wood": "wood", "k_inter": "intermediate", "k_char": "char"}
REACTION_DH = {
    "R1_wood_to_tar": "DH_t",
    "R2_wood_to_gas": "DH_t",
    "R3_wood_to_intermediate": "DH_t",
    "R4_intermediate_to_char": "DH_c",
}


def _sub_value(line, value):
    """Replace the numeric value of a `key: <number>` YAML line."""
    return re.sub(r"(:\s*)[-\d.eE+]+", r"\g<1>%s" % value, line, count=1)


def patch_config(base_text, spec):
    """Apply a case spec to the base config text (line-preserving patch)."""
    out = []
    reaction = None
    section = None                      # 'solidCp' | 'solidCond' | None
    for line in base_text.splitlines(keepends=True):
        m = re.match(r"\s*-\s*name:\s*(\S+)", line)
        if m:
            reaction = m.group(1)
        if re.match(r"\s*solidCp:\s*($|#)", line):
            section = "solidCp"
        elif re.match(r"\s*solidCond:\s*($|#)", line):
            section = "solidCond"
        elif re.match(r"\s*chemicalProperties:", line):
            section = None
        if "name: wood_sphere_ax_calib" in line:
            line = line.replace("wood_sphere_ax_calib", spec.get("name", "leg"))
        if re.match(r"\s*endTime:", line) and "endTime" in spec:
            line = _sub_value(line, spec["endTime"])
        for key in ("vtk", "ckpt", "snap", "sampling"):
            pat = re.match(r"(\s*(?:path|output_dir):\s*)(%s_\S+)" % key, line)
            if pat:
                line = pat.group(1) + key + "\n"
        if reaction == "R3_wood_to_intermediate" and "A_is" in spec:
            if "rate-constant:" in line:
                line = re.sub(r"A:\s*[-\d.eE+]+", "A: %s" % spec["A_is"], line)
        if reaction in REACTION_DH and re.match(r"\s*deltaH:", line):
            knob = REACTION_DH[reaction]
            if knob in spec:
                line = "    deltaH: %s\n" % spec[knob]
        if section == "solidCp":
            for knob, keys in CP_KEYS.items():
                if knob not in spec:
                    continue
                targets = (keys,) if isinstance(keys, str) else keys
                pat = r"\s*(?:%s):\s*[-\d.eE+]+\s*($|#)" % "|".join(targets)
                if re.match(pat, line):
                    line = _sub_value(line, spec[knob])
        if section == "solidCond":
            for knob, key in K_KEYS.items():
                if knob in spec and re.match(r"\s*%s:\s*[-\d.eE+]+\s*($|#)" % key, line):
                    line = _sub_value(line, spec[knob])
        if re.match(r"\s*surfaceH:", line) and "hconv" in spec:
            line = "      surfaceH: %s\n" % spec["hconv"]
        # --- initial solid bulk density --------------------------------------
        # COMSOL declares rho_w_init = 630 kg/m3 as the SKELETON density and
        # rho_b = (1-eps)*rho_w_init = 378 as the dry bulk density
        # (docs/comsol/pyrolysis_wood_solid_species_variables.txt line 1), so the
        # apparent inventory the solver needs is `bulk`, not rho_w_init.  Both
        # the zone density and the wood seed follow it.
        if "bulk" in spec:
            if re.match(r"\s*rho:\s*[\d.eE+-]+\s*#\s*COMSOL rho_w_init", line):
                line = _sub_value(line, spec["bulk"])
            if re.match(r"\s*value:\s*[\d.eE+-]+\s*#\s*表观密度", line):
                line = _sub_value(line, spec["bulk"])
        out.append(line)
    return "".join(out)


def score(leg):
    samp = os.path.join(leg, "sampling")
    if not os.path.isdir(samp):
        return None
    m = _cmp.compute_metrics(samp)
    # Keep a flat copy of the sampling CSVs at the leg root: `sampling/` is
    # gitignored (repo convention), while data/benchmark/*_legs/<leg>/*.csv is
    # how the archived legs are committed (see plot_ax_of_macro_tga.py).
    for name in sorted(os.listdir(samp)):
        if name.endswith(".csv"):
            with open(os.path.join(samp, name), encoding="utf-8", errors="replace") as src:
                body = src.read()
            with open(os.path.join(leg, name), "w", encoding="utf-8") as dst:
                dst.write(body)
    with open(os.path.join(leg, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2)
    _cmp.make_figure(samp, os.path.join(leg, "compare.png"), m,
                     "wood sphere: %s vs experiment (Park 2010)"
                     % os.path.basename(os.path.abspath(leg)))
    s = m["series"]
    m["score"] = (s["T_center"]["rmse"] / 25.0 + s["T_middle"]["rmse"] / 15.0
                  + s["T_surface"]["rmse"] / 20.0 + s["Y"]["rmse"] / 0.05)
    with open(os.path.join(leg, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(m, fh, indent=2)
    return m


def parse_spec(text):
    spec = {}
    for kv in text.split(","):
        kv = kv.strip()
        if not kv:
            continue
        k, v = kv.split("=", 1)
        spec[k.strip()] = v.strip()
    if "name" not in spec:
        spec["name"] = "leg_" + "_".join(
            "%s%s" % (k, v) for k, v in spec.items()).replace(".", "p")
    return spec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=os.path.join(ROOT, "configs",
                                                   "wood_sphere_ax_calib.yaml"))
    ap.add_argument("--runs", default=os.path.join(ROOT, "data", "benchmark",
                                                   "wood_sphere_legs"))
    ap.add_argument("--spec", action="append", default=[],
                    help="case spec, e.g. 'name=h20,hconv=20' (repeatable)")
    ap.add_argument("--spec-file", default=None,
                    help="text file with one case spec per line (# comments)")
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--force", action="store_true",
                    help="re-run legs that already have sampling/")
    ap.add_argument("--endTime", default="615.0")
    args = ap.parse_args()

    with open(args.base, encoding="utf-8") as fh:
        base_text = fh.read()

    specs = [parse_spec(t) for t in args.spec]
    if args.spec_file:
        with open(args.spec_file, encoding="utf-8-sig") as fh:
            for line in fh:
                line = line.strip().lstrip("\ufeff")
                if line and not line.startswith("#"):
                    specs.append(parse_spec(line))
    if not specs:
        specs = [parse_spec("name=baseline")]
    for spec in specs:
        spec.setdefault("endTime", args.endTime)

    os.makedirs(args.runs, exist_ok=True)
    log = lambda msg: print(msg, flush=True)

    # ---- phase 1: run (bounded parallelism) --------------------------------
    queue = []
    for spec in specs:
        leg = os.path.join(args.runs, spec["name"])
        if os.path.isdir(os.path.join(leg, "sampling")) and not args.force:
            log("LEG %-22s reuse existing sampling/" % spec["name"])
            continue
        os.makedirs(leg, exist_ok=True)
        with open(os.path.join(leg, "config.yaml"), "w", encoding="utf-8") as fh:
            fh.write(patch_config(base_text, spec))
        queue.append((spec, leg))

    active = []
    while queue or active:
        while queue and len(active) < args.jobs:
            spec, leg = queue.pop(0)
            # stdout goes to a FILE, not a pipe: with a pipe the parent cannot
            # start reading leg N+1 until leg N exits (communicate() is
            # sequential), so a verbose child fills the ~64 KB OS pipe buffer
            # and blocks -- measured: three legs stalled at 3.4 s of
            # CPU while the first one ran.  A file has no such bound.
            log_fh = open(os.path.join(leg, "run.log"), "w", encoding="utf-8")
            p = subprocess.Popen(
                [sys.executable, "-m", "cli", "-c", "config.yaml"],
                cwd=leg, env=dict(os.environ), stdout=log_fh,
                stderr=subprocess.STDOUT)
            active.append((spec, leg, p, time.time(), log_fh))
            log("START %-22s (pid %s)" % (spec["name"], p.pid))
        spec, leg, p, t0, log_fh = active.pop(0)
        p.communicate()
        log_fh.close()
        dt = time.time() - t0
        ok = p.returncode == 0 and os.path.isdir(os.path.join(leg, "sampling"))
        log("%-5s %-22s rc=%s (%.0f s)"
            % ("DONE" if ok else "FAIL", spec["name"], p.returncode, dt))

    # ---- phase 2: score every leg -----------------------------------------
    rows = []
    for spec in specs:
        m = score(os.path.join(args.runs, spec["name"]))
        if m is None:
            log("LEG %-22s has no sampling/ -- skipped" % spec["name"])
            continue
        s = m["series"]
        rows.append({
            "name": spec["name"],
            "hconv": spec.get("hconv", ""),
            "A_is": spec.get("A_is", ""),
            "DH_t": spec.get("DH_t", ""),
            "DH_c": spec.get("DH_c", ""),
            "cp_wood": spec.get("cp_wood", ""),
            "cp_solid": spec.get("cp_solid", ""),
            "k_wood": spec.get("k_wood", ""),
            "k_inter": spec.get("k_inter", ""),
            "k_char": spec.get("k_char", ""),
            "bulk": spec.get("bulk", ""),
            "endTime": spec.get("endTime", ""),
            "score": m["score"],
            "RMSE_T_center": s["T_center"]["rmse"],
            "RMSE_T_middle": s["T_middle"]["rmse"],
            "RMSE_T_surface": s["T_surface"]["rmse"],
            "RMSE_Y": s["Y"]["rmse"],
            "Bias_T_center": s["T_center"]["bias"],
            "Bias_T_middle": s["T_middle"]["bias"],
            "Bias_T_surface": s["T_surface"]["bias"],
            "Bias_Y": s["Y"]["bias"],
            "t_Y90_lbm": m["anchors"]["t_Y_0.9_lbm"],
            "t_Y50_lbm": m["anchors"]["t_Y_0.5_lbm"],
            "Y_end_lbm": m["anchors"]["Y_end_lbm"],
        })
        print("%-22s score=%8.3f | RMSE Tc %6.2f Tm %6.2f Ts %6.2f Y %.4f"
              % (rows[-1]["name"], rows[-1]["score"], rows[-1]["RMSE_T_center"],
                 rows[-1]["RMSE_T_middle"], rows[-1]["RMSE_T_surface"],
                 rows[-1]["RMSE_Y"]), flush=True)

    rows.sort(key=lambda r: r["score"])
    out_csv = os.path.join(args.runs, "sweep_results.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else ["name"])
        w.writeheader()
        w.writerows(rows)
    print("ranking written to %s" % out_csv)
    if rows:
        print("BEST: %s (score %.3f)" % (rows[0]["name"], rows[0]["score"]))


if __name__ == "__main__":
    main()

"""Audit (and A/B measure) the ``@ti.data_oriented`` attribute-hook chain.

Role:
    Report how many taichi attribute hooks sit in the MRO of the composed
    2D/3D solver classes, and (per-process) measure the cost of that chain.

Callers:
    ``scripts/experiments/ax_perf_profile.py --mode profile`` (the ranking that
    found it), the 2D/3D host-hotpath work in ``perf/2d3d-host-hotpath``.

Why this exists
---------------
``@ti.data_oriented`` installs ``cls.__getattribute__ = _getattr``
(``.venv/Lib/site-packages/taichi/lang/kernel_impl.py:1239``) and ``_getattr``
resolves the parent lookup with ``super(cls, self).__getattribute__(item)``
(``:1221``).  With N decorated classes in one MRO a single ``self.x`` read
recurses N times, each level paying ``cls.__dict__.get(item)`` (``:1215``) plus
``hasattr(x, "_is_wrapped_kernel")`` (``:1222``).  ``LBM2DSolver``/``LBM3DSolver``
compose seven decorated mixins over a decorated base => 8 hooks, while
``LBM2DAxialSolver`` has 2.  cProfile on the 2D production leg measured
``_getattr`` at 941 calls/step (47.4 % of profiled self time).

``_getattr`` only *wraps* a class kernel (``wrapped._is_classkernel``, ``:1229``,
i.e. a ``@ti.kernel`` whose first parameter is not ``self``) into
``_BoundedDifferentiableMethod``.  For an ordinary instance kernel every level of
the chain is pure overhead returning the same bound method, so a class that
defines no class kernel may drop the decorator without changing how its kernels
bind -- the decorated class that remains in the MRO still performs the lookup,
and ``_data_oriented`` is inherited by every subclass
(``kernel_impl.py:1162`` reads it off ``type(kernel_owner)``).

Usage::

    python scripts/experiments/lbm2d3d_dataoriented_chain.py --audit
    python scripts/experiments/lbm2d3d_dataoriented_chain.py --format 2d --leg intact    --out _tmp/perf/chain_intact.json
    python scripts/experiments/lbm2d3d_dataoriented_chain.py --format 2d --leg collapsed --out _tmp/perf/chain_collapsed.json
    python scripts/experiments/lbm2d3d_dataoriented_chain.py --compare _tmp/perf/chain_intact.json _tmp/perf/chain_collapsed.json
    python scripts/experiments/lbm2d3d_dataoriented_chain.py --format 2d --interleave 8 --config <cfg> --steps 50 --threads 16

``--leg`` is one process per leg (the loader calls ``ti.reset()``, so two loads
cannot share a process).  ``--interleave N`` is the paired alternative: both arms
run in ONE process on ONE solver, alternating in N-step blocks with the order
flipped every block, so machine drift cancels instead of swamping the effect
(this box's same-arm spread is ~8-21 %, i.e. larger than the chain's ~7 %).

``--leg collapsed`` pops ``__getattribute__``/``_data_oriented`` from the
decorated classes that define no class kernel, keeping the composed leaf and the
shared base (``--aggressive`` also drops the base).  All prints stay ASCII: the
native Windows console is GBK and a non-encodable literal would raise only after
the whole computation finished.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import inspect
import json
import os
import pathlib
import statistics
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[2]

FORMATS: dict[str, tuple[str, str]] = {
    "2d": ("LBM.LBM2D", "LBM2DSolver"),
    "3d": ("LBM.LBM3D", "LBM3DSolver"),
    "ax": ("LBM.LBM_ax", "LBM2DAxialSolver"),
}

FACES: dict[int, tuple[str, ...]] = {
    2: ("left", "right", "down", "up"),
    3: ("left", "right", "down", "up", "forward", "back"),
}

#: Classes that keep the decorator even when they define no class kernel.
BASES: dict[str, str] = {"2d": "LBM2DBase", "3d": "LBM3DBase", "ax": "AxialEvolution"}

#: The mixins whose ``@ti.data_oriented`` the landing removed.
#: Static on purpose: after the landing ``strip_candidates()`` legitimately returns an
#: empty list, and the paired A/B must still be able to rebuild the "before" arm.
MIXINS: dict[str, tuple[str, ...]] = {
    "2d": ("LBM2DStepSources", "LBM2DEvolution", "LBM2DBoundary", "LBM2DInput",
           "LBM2DOutput", "LBM2DInitialization"),
    "3d": ("LBM3DStepSources", "LBM3DEvolution", "LBM3DBoundary", "LBM3DInput",
           "LBM3DOutput", "LBM3DInitialization"),
    "ax": (),  # ax carried 2 hooks from the start: there is no "before" arm to rebuild.
}


def solver_class(fmt: str):
    module_name, attr = FORMATS[fmt]
    module = __import__(module_name, fromlist=[attr])
    return getattr(module, attr)


# --------------------------------------------------------------------------
# static audit (no taichi runtime, no JIT)
# --------------------------------------------------------------------------
def _decorator_names(node: ast.AST) -> list[str]:
    names: list[str] = []
    for dec in getattr(node, "decorator_list", []):
        if isinstance(dec, ast.Name):
            names.append(dec.id)
        elif isinstance(dec, ast.Attribute):
            names.append(dec.attr)
        elif isinstance(dec, ast.Call):
            func = dec.func
            names.append(func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "?"))
    return names


def class_def_stats(klass) -> dict | None:
    """Kernels / class-kernels / properties a class defines, from its own source."""
    try:
        src = inspect.getsourcefile(klass)
        first = inspect.getsourcelines(klass)[1]
    except (OSError, TypeError):
        return None
    if not src:
        return None
    path = pathlib.Path(src)
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None

    best: ast.ClassDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == klass.__name__:
            if best is None or abs(node.lineno - first) < abs(best.lineno - first):
                best = node
    if best is None:
        return None

    kernels = class_kernels = props = static_kernels = 0
    for node in ast.walk(best):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        decs = _decorator_names(node)
        if "kernel" in decs:
            kernels += 1
            args = [a.arg for a in node.args.args]
            if not args or args[0] != "self":
                class_kernels += 1
            if "staticmethod" in decs or "classmethod" in decs:
                static_kernels += 1
        if "property" in decs:
            props += 1
    return {
        "file": str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path),
        "line": best.lineno,
        "kernels": kernels,
        "class_kernels": class_kernels,
        "properties": props,
        "static_kernels": static_kernels,
    }


def mro_rows(fmt: str) -> list[dict]:
    cls = solver_class(fmt)
    rows: list[dict] = []
    for klass in cls.__mro__:
        hooked = klass is not object and "__getattribute__" in klass.__dict__
        stats = class_def_stats(klass) or {}
        rows.append(
            {
                "name": klass.__name__,
                "hooked": hooked,
                "data_oriented": bool(klass.__dict__.get("_data_oriented", False)),
                **stats,
            }
        )
    return rows


def strip_candidates(fmt: str, aggressive: bool = False) -> tuple[list[str], list[str]]:
    """(to_strip, to_keep) -- hooked classes that define no class kernel."""
    keep_base = BASES.get(fmt)
    to_strip: list[str] = []
    to_keep: list[str] = []
    for row in mro_rows(fmt):
        if not row["hooked"]:
            continue
        if row.get("class_kernels"):
            to_keep.append(row["name"] + " (defines class kernel)")
            continue
        if row["name"] in (FORMATS[fmt][1], keep_base) and not aggressive:
            to_keep.append(row["name"] + " (composed leaf/base)")
            continue
        if row["name"] in (FORMATS[fmt][1],) and aggressive:
            to_keep.append(row["name"] + " (composed leaf)")
            continue
        to_strip.append(row["name"])
    return to_strip, to_keep


def audit(fmt: str, aggressive: bool) -> tuple[int, int, int]:
    """Print the MRO report; return (strip_candidates, hooks, kernels_in_mro).

    `kernels_in_mro` is the read-teeth witness: after the chain collapse the strip
    candidate count is legitimately ZERO, so "0 candidates" alone cannot distinguish
    "the fix landed" from "the class table was never read".
    """
    rows = mro_rows(fmt)
    print(f"# format = {fmt}   solver = {FORMATS[fmt][1]}")
    print(f"{'class':24s} {'hook':5s} {'data-or':8s} {'kern':5s} {'clsk':5s} {'prop':5s} {'where'}")
    for row in rows:
        where = f"{row.get('file', '?')}:{row.get('line', '?')}"
        print(
            f"{row['name']:24s} {str(row['hooked']):5s} {str(row['data_oriented']):8s} "
            f"{row.get('kernels', '-'):<5} {row.get('class_kernels', '-'):<5} "
            f"{row.get('properties', '-'):<5} {where}"
        )
    hooks = sum(1 for r in rows if r["hooked"])
    kernels = sum(int(r.get("kernels") or 0) for r in rows)
    strip, keep = strip_candidates(fmt, aggressive)
    print(f"\nhooks in MRO = {hooks}  (each `self.x` read recurses once per hook)")
    print(f"strip candidates = {len(strip)}: {', '.join(strip)}")
    print(f"kept decorated   = {', '.join(keep)}")
    print(f"hooks after strip = {hooks - len(strip)}")
    print(f"kernels in MRO   = {kernels}  (read-teeth witness)")
    if not strip:
        print("nothing to strip for this format (already minimal)")
    return len(strip), hooks, kernels


# --------------------------------------------------------------------------
# measurement
# --------------------------------------------------------------------------
def _case(dim: int):
    from copy import deepcopy

    from LBM.config._case_factory import build_case
    from LBM.config._config_validator import validate_config

    n = 16 if dim == 2 else 8
    ny = 32 if dim == 2 else 6
    nz = 1 if dim == 2 else 6
    cfg = build_case(
        dim=dim, nx=n, ny=ny, nz=nz,
        dx=1.0 / n, dt=1.0 / n**2,
        name=f"chain{dim}d", chemistry=True, temperature=False,
        viscosity=0.05, bc=dict.fromkeys(FACES[dim], "wall"),
    )
    cfg["basic"].update(arch="cpu", streaming="ab", collision="bgk", units="lattice")
    chem = cfg["chemicalProperties"]
    template = deepcopy(chem["species"]["N2"])
    template["diffusitivity"] = {"type": "constant", "value": 0.05}
    chem["species"] = {k: deepcopy(template) for k in ("N2", "A", "B")}
    for k in ("B", "N2"):
        chem["species"][k]["diffusitivity"]["value"] = 0.015
    chem["inertSpecie"] = "N2"
    chem["reactions"] = []
    chem["diffusionForm"] = "mass_fraction"
    for face in cfg["boundaryCondition"].values():
        face["chemical"] = {"type": "zeroGradient"}
    assert validate_config(cfg, dim=dim) == 0, cfg
    return cfg


def collapse(fmt: str, aggressive: bool) -> tuple[list[str], list[str]]:
    """Del the taichi attribute hook from every strip candidate (class-level).

    ``klass.__dict__`` is a read-only ``mappingproxy`` -- the hook is removed with
    ``delattr`` (i.e. through ``type.__delattr__``), never by mutating the view.
    """
    cls = solver_class(fmt)
    by_name = {k.__name__: k for k in cls.__mro__}
    strip, keep = strip_candidates(fmt, aggressive)
    done: list[str] = []
    for name in strip:
        klass = by_name[name]
        if "__getattribute__" in klass.__dict__:
            delattr(klass, "__getattribute__")
        if "_data_oriented" in klass.__dict__:
            delattr(klass, "_data_oriented")
        done.append(name)
    return done, keep


def install_hook_counters(fmt: str) -> tuple[dict, list[tuple[type, object]]]:
    """Count every hook invocation, including the nested ones."""
    cls = solver_class(fmt)
    counter = {"calls": 0}
    saved: list[tuple[type, object]] = []

    def make(original):
        def counting(self, item):
            counter["calls"] += 1
            return original(self, item)
        return counting

    for klass in cls.__mro__:
        if klass is object:
            continue
        original = klass.__dict__.get("__getattribute__")
        if original is None:
            continue
        saved.append((klass, original))
        klass.__getattribute__ = make(original)
    return counter, saved


def restore_hook_counters(saved) -> None:
    for klass, original in saved:
        klass.__getattribute__ = original


def _digest(array) -> str:
    import numpy as np

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _logical(lb, field):
    helper = getattr(lb, "_logical_arr", None)
    return helper(field) if helper is not None else field.to_numpy()


def state_hashes(lb) -> dict[str, str]:
    import numpy as np

    out: dict[str, str] = {}
    for name in ("rho", "v"):
        field = getattr(lb, name, None)
        if field is not None:
            out[name] = _digest(np.asarray(_logical(lb, field)))
    comps = getattr(lb, "f_comp", None)
    if comps is not None:
        for q, field in enumerate(comps):
            out[f"f{q}"] = _digest(np.asarray(_logical(lb, field)))
    for sp in getattr(lb, "species", []):
        out[f"S_{sp.name}"] = _digest(np.asarray(_logical(lb, sp.S)))
        g = getattr(sp, "g_comp", None)
        if g is not None:
            for q, field in enumerate(g):
                out[f"g_{sp.name}_{q}"] = _digest(np.asarray(_logical(lb, field)))
    return out


def _maybe_collapse(fmt: str, leg: str, aggressive: bool) -> tuple[list[str], list[str]]:
    """Strip BEFORE the solver is built: the load path itself calls kernels
    (init_kernel, BC stamping), so patching here means the whole leg runs on the
    collapsed chain -- not just the timed steps."""
    if leg != "collapsed":
        return [], []
    stripped, kept = collapse(fmt, aggressive)
    print(f"stripped hooks from {len(stripped)} classes: {', '.join(stripped)}", flush=True)
    print(f"kept decorated: {', '.join(kept)}", flush=True)
    return stripped, kept


def _time_and_hash(lb, fmt: str, leg: str, steps: int, count_steps: int,
                   stripped: list[str], kept: list[str]) -> dict:
    """Count hook calls over `count_steps` steps, then time `steps` and hash state."""
    counter, saved = install_hook_counters(fmt)
    t0 = time.perf_counter()
    for _ in range(count_steps):
        lb.step()
    count_wall = time.perf_counter() - t0
    calls = counter["calls"]
    restore_hook_counters(saved)
    print(
        f"hook calls: {calls} over {count_steps} steps = {calls / count_steps:.1f}/step "
        f"({count_wall:.3f} s incl. JIT)",
        flush=True,
    )

    per_step_ms: list[float] = []
    for _ in range(steps):
        t0 = time.perf_counter()
        lb.step()
        per_step_ms.append((time.perf_counter() - t0) * 1e3)
    hashes = state_hashes(lb)
    result = {
        "format": fmt,
        "leg": leg,
        "steps": steps,
        "count_steps": count_steps,
        "hook_calls_per_step": calls / count_steps,
        "stripped": stripped,
        "kept": kept,
        "step_ms": {
            "median": statistics.median(per_step_ms),
            "mean": statistics.fmean(per_step_ms),
            "min": min(per_step_ms),
            "max": max(per_step_ms),
        },
        "hashes": hashes,
    }
    if len(hashes) < 5:
        print(f"NO TEETH: only {len(hashes)} hashed fields", flush=True)
    print(
        f"step_ms median = {result['step_ms']['median']:.4f} "
        f"mean = {result['step_ms']['mean']:.4f} min = {result['step_ms']['min']:.4f}",
        flush=True,
    )
    for key in sorted(hashes):
        print(f"  sha {key:16s} {hashes[key]}", flush=True)
    return result


def _arm_classes(fmt: str) -> list[type]:
    """The mixins to toggle: the 6 whose decorator the landing removed.

    Why the paired A/B exists at all: a one-process-per-leg A/B cannot resolve an
    effect the size of this box's run-to-run spread.  The ax substep-cache round
     measured +-21 % on the SAME arm, and the 2D production leg's
    staged kernel times moved ~8 % between two runs of the same tree.
    """
    cls = solver_class(fmt)
    by_name = {k.__name__: k for k in cls.__mro__}
    names = MIXINS.get(fmt, ())
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SystemExit(
            f"NO TEETH: {fmt} MRO lacks {missing} -- the mixin table is stale, "
            "so no arm can be built"
        )
    if not names:
        raise SystemExit(
            f"NO TEETH: {fmt} has no 'before' arm (it never carried more than 2 hooks)"
        )
    return [by_name[n] for n in names]


def _set_arm(classes, prefix: bool) -> None:
    """Switch the chain to one arm.

    ``prefix=True`` re-applies ``@ti.data_oriented`` -- the very call that installs
    the hook (``.venv/Lib/site-packages/taichi/lang/kernel_impl.py:1239``) -- so the
    "before" arm is reconstructed by the same decorator that created it, not by a
    hand-rolled imitation.  ``prefix=False`` removes it again (``delattr``: a class's
    ``__dict__`` is a read-only ``mappingproxy``, so it cannot be written through).
    """
    import taichi as ti

    for klass in classes:
        if prefix:
            ti.data_oriented(klass)
        else:
            if "__getattribute__" in klass.__dict__:
                delattr(klass, "__getattribute__")
            if "_data_oriented" in klass.__dict__:
                delattr(klass, "_data_oriented")


def _time_interleaved(lb, fmt: str, steps: int, blocks: int, aggressive: bool,
                      count_steps: int) -> dict:
    """Paired A/B: alternate both arms on the SAME solver, block by block.

    Arms: ``landed`` (the tree as it stands, 2 hooks) and ``prefix`` (the same tree
    with ``@ti.data_oriented`` re-applied to the 6 mixins, 8 hooks).  A positive
    ``paired_savings_ms`` means the landing is FASTER.
    """
    classes = _arm_classes(fmt)
    print(f"interleaved A/B: {blocks} blocks x {steps} steps x 2 arms "
          f"({len(classes)} mixins toggled)", flush=True)

    # Warm up BOTH arms before timing.  The first ``lb.step()`` of the process
    # compiles the step kernels lazily, and a JIT block inside a timed block poisons
    # mean/max (the first run of this mode put 125087 ms into one "landed" step).
    warm = max(5, steps // 5)
    for arm in ("landed", "prefix"):
        _set_arm(classes, prefix=(arm == "prefix"))
        for _ in range(warm):
            lb.step()
    print(f"  warmed up {warm} steps per arm (JIT is outside the timed blocks)", flush=True)

    samples: dict[str, list[float]] = {"landed": [], "prefix": []}
    block_medians: dict[str, list[float]] = {"landed": [], "prefix": []}
    for b in range(blocks):
        # Flip the order every block so a monotone drift cannot favour one arm.
        order = ("landed", "prefix") if b % 2 == 0 else ("prefix", "landed")
        for arm in order:
            _set_arm(classes, prefix=(arm == "prefix"))
            this_block = []
            for _ in range(steps):
                t0 = time.perf_counter()
                lb.step()
                this_block.append((time.perf_counter() - t0) * 1e3)
            samples[arm].extend(this_block)
            block_medians[arm].append(statistics.median(this_block))

    # Hook counts per arm: counted in a short separate block (the counter wraps
    # __getattribute__ itself, so it must never overlap a timed block).
    calls = {}
    for arm in ("landed", "prefix"):
        _set_arm(classes, prefix=(arm == "prefix"))
        counter, saved = install_hook_counters(fmt)
        for _ in range(count_steps):
            lb.step()
        calls[arm] = counter["calls"] / count_steps
        restore_hook_counters(saved)
    _set_arm(classes, prefix=False)  # leave the process in the landed state

    # Self-check: a JIT/stall block inside a timed block shows up as one absurd
    # sample.  Warn loudly instead of quietly averaging it into the mean.
    outliers: list[str] = []
    for arm, v in samples.items():
        med = statistics.median(v)
        if med > 0 and max(v) > 20 * med:
            outliers.append(arm)
            print(
                f"  [WARN] {arm} arm max {max(v):.1f} ms is >20x its median {med:.4f} ms "
                "-- a stall/JIT block landed inside a timed block; mean/max are NOT quotable",
                flush=True,
            )

    paired = [p - l for l, p in zip(block_medians["landed"], block_medians["prefix"])]
    result = {
        "format": fmt,
        "leg": "interleaved",
        "steps": steps,
        "blocks": blocks,
        "aggressive": aggressive,
        "arm_step_ms": {
            arm: {
                "median": statistics.median(v),
                "mean": statistics.fmean(v),
                "min": min(v),
                "max": max(v),
                "n": len(v),
            }
            for arm, v in samples.items()
        },
        "block_medians": block_medians,
        "paired_savings_ms": {
            "mean": statistics.fmean(paired),
            "median": statistics.median(paired),
            "min": min(paired),
            "max": max(paired),
            "n": len(paired),
        },
        "hook_calls_per_step": calls,
        "outlier_arms": outliers,
        "warmup_steps": warm,
        "ratio": calls["prefix"] / calls["landed"] if calls["landed"] else None,
        "step_ms": {
            "median": statistics.median(samples["landed"]),
            "mean": statistics.fmean(samples["landed"]),
            "min": min(samples["landed"]),
            "max": max(samples["landed"]),
        },
    }
    for arm in ("landed", "prefix"):
        a = result["arm_step_ms"][arm]
        print(
            f"  arm {arm:7s}: median {a['median']:.4f}  mean {a['mean']:.4f}  "
            f"min {a['min']:.4f}  max {a['max']:.4f}  n={a['n']}",
            flush=True,
        )
    p = result["paired_savings_ms"]
    print(
        f"  paired per-block saving (prefix - landed): mean {p['mean']:+.4f} ms  "
        f"median {p['median']:+.4f}  range [{p['min']:+.4f}, {p['max']:+.4f}]  n={p['n']}",
        flush=True,
    )
    print(
        f"  hook calls/step: landed {calls['landed']:.1f}  prefix {calls['prefix']:.1f}  "
        f"({result['ratio']:.2f}x)",
        flush=True,
    )
    print(
        "  per-block savings: "
        + " ".join(f"{v:+.4f}" for v in paired),
        flush=True,
    )
    return result


def measure(fmt: str, leg: str, steps: int, count_steps: int, aggressive: bool,
            interleave: int = 0) -> dict:
    import LBM
    from LBM.app import run_case

    dim = 2 if fmt == "2d" else 3 if fmt == "3d" else 2
    print(f"LBM.__file__ = {LBM.__file__}", flush=True)
    print(f"fmt = {fmt}  leg = {leg}  steps = {steps}  count_steps = {count_steps}", flush=True)

    stripped, kept = _maybe_collapse(fmt, leg, aggressive)

    lb = run_case(_case(dim), steps=0)
    if interleave > 0:
        # Both arms are switched inside this process; nothing is collapsed at load.
        return _time_interleaved(lb, fmt, steps, interleave, aggressive, count_steps)
    return _time_and_hash(lb, fmt, leg, steps, count_steps, stripped, kept)


def _patch_ti_init(arch: str | None, threads: int | None) -> None:
    """Inject arch/threads into whatever ``ti.init`` the loader calls.

    ``arch`` is an OVERRIDE (the loader passes ``arch=`` as a keyword, so
    ``setdefault`` would lose to the config): production 2D/3D configs carry
    ``arch: gpu`` and these readings must stay on the CPU path.
    """
    import taichi as ti

    orig = ti.init

    def _init(*a, **kw):
        if threads is not None:
            kw.setdefault("cpu_max_num_threads", int(threads))
        if arch is not None:
            kw["arch"] = getattr(ti, arch)
        return orig(*a, **kw)

    ti.init = _init


def measure_cfg(config: str, fmt: str, leg: str, steps: int, count_steps: int,
                aggressive: bool, threads: int | None, no_scalars: bool,
                arch: str | None, interleave: int = 0) -> dict:
    """Same A/B on a REAL config (the production grid), not the synthetic case."""
    import logging

    from ax_perf_profile import build_solver, load_cfg, solver_format

    import LBM

    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    _patch_ti_init(arch, threads)
    log = logging.getLogger("chain")
    if not log.handlers:
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
        log.addHandler(h)
        log.setLevel(logging.WARNING)

    print(f"LBM.__file__ = {LBM.__file__}", flush=True)
    print(f"config = {config}  fmt = {fmt}  leg = {leg}  steps = {steps}  "
          f"threads = {threads}", flush=True)
    stripped, kept = ([], []) if interleave > 0 else _maybe_collapse(fmt, leg, aggressive)

    cfg = load_cfg(pathlib.Path(config), None, None, None, None, no_scalars)
    lb = build_solver(cfg, log)
    got = solver_format(lb)
    if got != fmt:
        # No guessing: the config decides the format, and a mismatch means the
        # strip list (hence the collapse) was computed for the wrong MRO.
        raise SystemExit(f"--format {fmt} does not match the solver this config built: {got}")

    if interleave > 0:
        # Both arms are switched inside this process; nothing is collapsed at load.
        result = _time_interleaved(lb, fmt, steps, interleave, aggressive, count_steps)
    else:
        result = _time_and_hash(lb, fmt, leg, steps, count_steps, stripped, kept)
    result["config"] = str(config)
    result["threads"] = threads
    return result


def compare(paths: list[str]) -> int:
    for path in paths:
        if not pathlib.Path(path).is_file():
            print(f"MISSING: {path} -- nothing to compare (a crashed leg leaves no JSON)")
            return 2
    a = json.loads(pathlib.Path(paths[0]).read_text(encoding="utf-8"))
    b = json.loads(pathlib.Path(paths[1]).read_text(encoding="utf-8"))
    print(f"A = {paths[0]}  leg={a['leg']}  stripped={a.get('stripped')}")
    print(f"B = {paths[1]}  leg={b['leg']}  stripped={b.get('stripped')}")
    if a["leg"] == b["leg"] and a.get("stripped") == b.get("stripped"):
        # Two runs of the same configuration: a green "BITWISE: OK" here would be
        # an empty claim, and the hook-count ratio would be ~1.0 by construction.
        print(
            f"NO TEETH: both legs are '{a['leg']}' with the same strip list "
            f"({len(a.get('stripped') or [])} classes) -- this compares nothing"
        )
        return 2
    sound = a["steps"] == b["steps"] and a["count_steps"] == b["count_steps"]
    if not sound:
        print(f"NOT COMPARABLE: step counts differ ({a['steps']} vs {b['steps']})")
        return 2
    mismatched = sorted(k for k in a["hashes"] if a["hashes"][k] != b["hashes"].get(k))
    common = sorted(set(a["hashes"]) & set(b["hashes"]))
    print(f"hashed fields: A={len(a['hashes'])} B={len(b['hashes'])} common={len(common)}")
    if len(common) < 5:
        print("NO TEETH: almost nothing was hashed")
        return 2
    if mismatched:
        print(f"BITWISE: MISMATCH in {len(mismatched)} field(s): {', '.join(mismatched)}")
    else:
        print(f"BITWISE: OK ({len(common)} fields identical)")
    ma, mb = a["step_ms"]["median"], b["step_ms"]["median"]
    ca, cb = a["hook_calls_per_step"], b["hook_calls_per_step"]
    print(f"hook calls/step: A={ca:.1f}  B={cb:.1f}  ({ca / max(cb, 1e-9):.2f}x)")
    print(f"step_ms median: A={ma:.4f}  B={mb:.4f}  delta={mb - ma:+.4f} ({(mb / ma - 1) * 100:+.1f}%)")
    return 0 if not mismatched else 1


def _write_json(result: dict, out: str | None) -> None:
    if not out:
        return
    path = pathlib.Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"[chain] wrote {path}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit/A-B the @ti.data_oriented hook chain on 2D/3D solvers")
    parser.add_argument("--audit", action="store_true", help="static report only (default)")
    parser.add_argument("--format", default=None, help="ax | 2d | 3d (default: all for --audit)")
    parser.add_argument("--leg", choices=("intact", "collapsed"), default=None)
    parser.add_argument("--steps", type=int, default=30, help="timed steps")
    parser.add_argument("--count-steps", type=int, default=3, help="steps used to count hook calls")
    parser.add_argument("--aggressive", action="store_true", help="also strip the shared base class")
    parser.add_argument("--config", default=None, help="run the A/B on a real config instead of the synthetic case")
    parser.add_argument("--threads", type=int, default=None, help="cpu_max_num_threads for --config runs")
    parser.add_argument("--arch", default=None, help="cpu | gpu | cuda | vulkan (--config runs; overrides the config)")
    parser.add_argument("--no-scalars", action="store_true", help="drop the scalar sections (--config runs)")
    parser.add_argument("--interleave", type=int, default=0,
                        help="paired A/B: alternate both arms on ONE solver in N blocks "
                             "(works on the landed tree too; ignores --leg)")
    parser.add_argument("--out", default=None, help="JSON output path (--leg mode)")
    parser.add_argument("--compare", nargs=2, default=None, metavar=("A", "B"))
    args = parser.parse_args(argv)

    if args.compare:
        return compare(args.compare)
    if args.interleave > 0:
        fmt = args.format or "2d"
        if args.config:
            result = measure_cfg(args.config, fmt, "interleaved", args.steps,
                                 args.count_steps, args.aggressive, args.threads,
                                 args.no_scalars, args.arch, interleave=args.interleave)
        else:
            result = measure(fmt, "interleaved", args.steps, args.count_steps,
                             args.aggressive, interleave=args.interleave)
        _write_json(result, args.out)
        return 0
    if args.leg:
        fmt = args.format or "2d"
        if args.config:
            result = measure_cfg(args.config, fmt, args.leg, args.steps,
                                 args.count_steps, args.aggressive, args.threads,
                                 args.no_scalars, args.arch)
        else:
            result = measure(fmt, args.leg, args.steps, args.count_steps, args.aggressive)
        _write_json(result, args.out)
        return 0

    formats = [args.format] if args.format else ["2d", "3d", "ax"]
    total_strip = 0
    total_kern = 0
    over: list[str] = []
    for fmt in formats:
        n_strip, hooks, kernels = audit(fmt, args.aggressive)
        total_strip += n_strip
        total_kern += kernels
        if hooks > 2:
            over.append(f"{fmt} ({hooks} hooks)")
        print()
    # Post-collapse the expected state is exactly 2 hooks per format (composed leaf +
    # shared base), so "no strip candidate" is a PASS here, not a missing gate.  The
    # read-teeth witness is the kernel count: an empty/unreadable class table yields 0.
    if total_kern == 0:
        print("NO TEETH: no kernel counted in any MRO -- the class table was not read")
        return 2
    if over:
        print(f"CHAIN REGRESSED: {', '.join(over)} -- a mixin re-acquired @ti.data_oriented")
        print("  (see the LBM2DSolver / LBM3DSolver Notes; --leg collapsed simulates the strip)")
        return 1
    print(f"OK: every format carries 2 hooks (composed leaf + base); {total_kern} kernels bound")
    if total_strip:
        print(f"NOTE: {total_strip} strip candidate(s) present -- this is the PRE-fix state")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Static task/launch + work census of the axisymmetric (ax) LBM step path.

WHY THIS EXISTS
---------------
On the ax solver the per-step wall time is dominated by *how many device tasks
the step issues* (each top-level loop in a ``@ti.kernel`` lowers to its own
task: one CUDA kernel launch on GPU, one parallel region on CPU) and by
``ti.sync`` / Python-scope device-scalar traffic, NOT by bytes moved (the whole
working set is ~1 MiB at production grid size and stays in L3).  A measured
profile of that kind is ````;
this instrument is the *static* half: it re-derives the task budget from the
current source tree so a report never has to quote line anchors from a tree
that has since moved.

It is deliberately pure stdlib + ``ast``: no Taichi import, no JIT, no field
allocation, so it runs in milliseconds and can be a gate.

WHAT IT COUNTS (per ``@ti.kernel``)
-----------------------------------
* ``tasks``      -- top-level loops in the kernel body.  Taichi lowers each
                    top-level for-loop to its own task/launch.  ``if
                    ti.static(...)`` at top level is compile-time, so its body
                    is counted as *conditional* tasks (reported separately, not
                    added to the unconditional count).
* ``serial``     -- top-level statements that are not loops: Taichi runs these
                    as a single-thread serial region (a full launch on GPU).
* ``fields``     -- every distinct field name touched by the kernel, following
                    calls into ``@ti.func`` helpers of the same class (one
                    expansion level is enough here: the helpers are inline
                    macros, so their accesses execute per cell).
* ``ops``        -- arithmetic/compare nodes inside the kernel (compute proxy).
* ``trans``      -- transcendental/expensive intrinsic calls (exp/log/pow/sqrt/
                    acos/...), which cost ~10-20x a multiply.
* ``atomics``    -- ``ti.atomic_*`` sites (force scatter etc.).
* ``dscalars``   -- ``[None]`` access on a device scalar *inside* a kernel
                    (an SNode read in the hot loop).
* ``inner_ser``  -- inner ``range()`` loops that are NOT ``ti.static``: these are
                    real runtime serial loops inside a parallel body.
* ``zero_skip``  -- ``continue``/``break`` count (divergence / early-out hints).

USAGE
-----
    python scripts/experiments/ax_step_task_census.py            # full report
    python scripts/experiments/ax_step_task_census.py --step-path # per-step budget
    python scripts/experiments/ax_step_task_census.py --kernel ab_step_fluid

CALIBRATION (instrument must self-certify -- do not quote the count blind)
-------------------------------------------------------------------------
On `configs/ax688_diag_surf_ofgas.yaml` at HEAD `226e0b84` this census reads
**12 parallel tasks + 0 serial** for the AB step, while Taichi's own kernel
profiler lists **13 `range_for` + 1 `_serial`** for the same step.  The single
delta is `ab_step_fluid`'s top level assignment block (`iw`/`i2`/`rw`/`delta`,
`_flow.py:888-891`): every value is a trace-time constant, so this census folds
it (it stores no field), but Taichi still emits one offloaded serial task for it
(measured 0.4 us).  So the static column is a LOWER bound by ~1 task per kernel
that carries such a block; cross-check against the profiler before quoting.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AX_DIR = ROOT / "src" / "LBM" / "LBM_ax"

TRANSCENDENTALS = {
    "exp", "log", "log2", "log10", "pow", "sqrt", "sin", "cos", "tan",
    "asin", "acos", "atan", "atan2", "tanh", "sinh", "cosh", "exp2",
    "erf", "cbrt",
}

# The production AB step path, in execution order, as called from
# ``AxialEvolution._step_ab``.  ``(label, owner_class, kernel_name, guard)``.
# guard: "always" | "cond" -- "cond" tasks are only issued for some configs.
STEP_PATH = [
    ("ibm pre-collision (IBM only)", "IBManager", "*ibm*", "opt"),
    ("flow.ab_step_fluid", "AxialFlowSolver", "ab_step_fluid", "always"),
    ("flow.apply_flow_BC", "AxialFlowSolver", "apply_flow_BC", "cond"),
    ("fused pyro-inject + reset_scalar_G", "AxialEvolution",
     "pyro_inject_and_reset_scalar_G", "always"),
    ("pyro: projection prepare", "AxialFlowSolver", "*pyro_projection_prepare*", "opt"),
    ("pyro: jacobi (x iters)", "AxialFlowSolver", "*pyro_projection_jacobi*", "opt"),
    ("pyro: swap (x iters)", "AxialFlowSolver", "*pyro_projection_swap*", "opt"),
    ("pyro: apply", "AxialFlowSolver", "*pyro_projection_apply*", "opt"),
    ("scalar.step_ab_scalar_sources", "AxialScalarSolver", "step_ab_scalar_sources", "cond"),
    ("substep flux (x m-1)", "AxialScalarSolver", "_radial_substep_flux_pass", "cond"),
    ("substep book (x m-1)", "AxialScalarSolver", "_radial_substep_book_pass", "cond"),
    ("flow.ab_macro_from_G", "AxialFlowSolver", "ab_macro_from_G", "always"),
    ("scalar.step_ab_macro_scalar", "AxialScalarSolver", "step_ab_macro_scalar", "cond"),
    ("scalar.apply_scalar_BC", "AxialScalarSolver", "apply_scalar_BC", "cond"),
    ("swap flow + scalar G (fused)", "AxialEvolution", "swap_flow_and_scalar_G", "always"),
    ("scalar.sync_scalar_g_at_boundary", "AxialScalarSolver", "sync_scalar_g_at_boundary", "cond"),
    ("refresh_evolution_fields", "AxialEvolution", "refresh_evolution_fields", "opt"),
]


@dataclass
class KernelInfo:
    cls: str
    name: str
    file: str
    line: int
    is_kernel: bool
    tasks: int = 0
    cond_tasks: int = 0
    serial: int = 0
    folded: int = 0
    fields: set = field(default_factory=set)
    ops: int = 0
    trans: int = 0
    atomics: int = 0
    dscalars: int = 0
    inner_ser: int = 0
    zero_skip: int = 0
    body: ast.AST | None = None

    @property
    def anchor(self) -> str:
        return f"{self.file}:{self.line}"


def _funcs_in_class(tree: ast.AST):
    """(class, funcdef, decorator-names) for every method."""
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                decs = []
                for d in item.decorator_list:
                    decs.append(ast.unparse(d))
                yield node.name, item, decs


def _collect_calls(node: ast.AST) -> set:
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            try:
                out.add(ast.unparse(sub.func))
            except Exception:  # pragma: no cover - unparse is total for py3.12
                pass
    return out


def _is_static_if(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    try:
        return "ti.static" in ast.unparse(node.test)
    except Exception:
        return False


def _stores_field(node: ast.AST) -> bool:
    """True when the statement writes through a subscript (field / device scalar).

    A top-level local assignment (``iw = nr - 1``) is folded at compile time and
    costs no task; a store into a field does cost one (measured with an IR probe:
    a bare ``g[1, 1] = 42`` lowers to its own offloaded task).
    """
    for sub in ast.walk(node):
        if isinstance(sub, (ast.Assign, ast.AugAssign)):
            targets = sub.targets if isinstance(sub, ast.Assign) else [sub.target]
            for t in targets:
                if isinstance(t, ast.Subscript):
                    return True
        if isinstance(sub, ast.Call):
            nm = ast.unparse(sub.func)
            if "atomic" in nm:
                return True
    return False


def classify(kernel: KernelInfo, helper_fields: dict) -> None:
    """Walk the kernel body: top-level loops = tasks, nested loops = serial."""
    body = kernel.body.body if kernel.body is not None else []

    def count_nested(node: ast.AST, top: bool) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.For):
                # ti.static() unrolls at compile time -> not a runtime serial loop
                is_static = "ti.static" in ast.unparse(sub.iter) or "ti.static" in ast.unparse(sub.target)
                if not is_static and not top:
                    kernel.inner_ser += 1
            elif isinstance(sub, ast.Break) or isinstance(sub, ast.Continue):
                kernel.zero_skip += 1
            elif isinstance(sub, ast.Call):
                name = ast.unparse(sub.func)
                short = name.split(".")[-1]
                if short in TRANSCENDENTALS:
                    kernel.trans += 1
                if name.startswith("ti.atomic") or ".atomic_" in name:
                    kernel.atomics += 1
            elif isinstance(sub, ast.BinOp) or isinstance(sub, ast.BoolOp):
                kernel.ops += 1
            elif isinstance(sub, ast.Compare):
                kernel.ops += 1
            elif isinstance(sub, ast.UnaryOp):
                kernel.ops += 1
            elif isinstance(sub, ast.Subscript):
                if isinstance(sub.slice, ast.Constant) and sub.slice.value is None:
                    kernel.dscalars += 1
                else:
                    try:
                        base = ast.unparse(sub.value)
                    except Exception:
                        base = ""
                    m = re.search(r"(?:self\.)?(?:LBM\.)?([A-Za-z_][A-Za-z_0-9]*)", base)
                    if m:
                        kernel.fields.add(m.group(1))

    def walk_body(of: ast.For) -> None:
        """Walk a top-level loop's *body/orelse*, not the loop node itself."""
        for stmt in list(of.body) + list(of.orelse):
            count_nested(stmt, top=False)

    for stmt in body:
        if isinstance(stmt, ast.For):
            kernel.tasks += 1
            walk_body(stmt)
        elif _is_static_if(stmt):
            # compile-time branch: its top-level loops are conditional tasks
            for inner in list(stmt.body) + list(stmt.orelse):
                if isinstance(inner, ast.For):
                    kernel.cond_tasks += 1
                    walk_body(inner)
                else:
                    count_nested(inner, top=False)
        elif _stores_field(stmt):
            # a top-level store outside any loop = its own serial task/launch
            kernel.serial += 1
            count_nested(stmt, top=True)
        else:
            kernel.folded += 1
            count_nested(stmt, top=True)

    # fields touched by the inlined @ti.func helpers this kernel calls
    calls = _collect_calls(kernel.body) if kernel.body is not None else set()
    for c in calls:
        short = c.split(".")[-1]
        if short in helper_fields:
            kernel.fields |= helper_fields[short]


def build():
    kernels: dict[str, KernelInfo] = {}
    helper_fields: dict[str, set] = {}
    for path in sorted(AX_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8", errors="replace"))
        for cls, fn, decs in _funcs_in_class(tree):
            is_kernel = any(d == "ti.kernel" for d in decs)
            is_func = any(d == "ti.func" for d in decs)
            if not (is_kernel or is_func):
                continue
            info = KernelInfo(cls, fn.name, path.name, fn.lineno, is_kernel, body=fn)
            classify(info, {})
            if is_kernel:
                kernels.setdefault(fn.name, info)
            else:
                helper_fields.setdefault(fn.name, info.fields)
    # second pass: resolve @ti.func field sets into kernels
    for info in kernels.values():
        calls = _collect_calls(info.body)
        for c in calls:
            short = c.split(".")[-1]
            if short in helper_fields:
                info.fields |= helper_fields[short]
    return kernels, helper_fields


def fmt_row(k: KernelInfo) -> str:
    return (
        f"| `{k.cls}.{k.name}` | {k.anchor} | {k.tasks} | {k.serial} | "
        f"{k.tasks + k.serial} | {k.cond_tasks} | {k.folded} | {k.ops} | {k.trans} | "
        f"{len(k.fields)} | {k.atomics} | {k.inner_ser} | {k.dscalars} |"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step-path", action="store_true")
    ap.add_argument("--kernel")
    ap.add_argument("--fields", action="store_true", help="print the field set per kernel")
    args = ap.parse_args()

    kernels, helpers = build()
    if not kernels:
        print("NO TEETH: no @ti.kernel found under", AX_DIR, file=sys.stderr)
        return 1

    if args.kernel:
        k = kernels.get(args.kernel)
        if k is None:
            print(f"no such kernel: {args.kernel}", file=sys.stderr)
            return 2
        print(fmt_row(k))
        if args.fields:
            print("fields:", ", ".join(sorted(k.fields)))
        return 0

    if args.step_path:
        total_always = total_cond = 0
        print("| # | step-path entry | kernel | anchor | par | ser | tasks | cond | ops | trans | fields | dscal |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for idx, (label, owner, pat, guard) in enumerate(STEP_PATH, 1):
            matches = []
            for name, k in kernels.items():
                if pat.startswith("*") and pat.endswith("*"):
                    if pat.strip("*") in name and k.cls == owner:
                        matches.append(k)
                elif name == pat and (owner == "*" or k.cls == owner):
                    matches.append(k)
            if not matches:
                print(f"| {idx} | {label} | _(host / not in LBM_ax)_ | - | 0 | 0 | 0 | 0 | 0 | 0 | - | - |")
                continue
            for k in matches:
                t = k.tasks + k.serial
                if guard == "always":
                    total_always += t
                elif guard == "cond":
                    total_cond += t
                print(
                    f"| {idx} | {label} | `{k.name}` | {k.anchor} | {k.tasks} | "
                    f"{k.serial} | {t} | {k.cond_tasks} | {k.ops} | {k.trans} | "
                    f"{len(k.fields)} | {k.dscalars} |"
                )
        print()
        print(f"unconditional tasks (CPU parallel regions / GPU launches): **{total_always}**")
        print(f"conditionally-reached tasks (temp+chem+porous config): **{total_cond}**")
        print(f"=> fully-featured step budget: **{total_always + total_cond}** tasks")
        return 0

    print(f"# ax kernel census -- {AX_DIR}")
    print(f"kernels: {len(kernels)}  (@ti.func helpers: {len(helpers)})")
    print()
    print("| kernel | anchor | par | ser | tasks | cond | folded | ops | trans | fields | atomics | inner_ser | dscalars |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for name in sorted(kernels, key=lambda n: -(kernels[n].tasks + kernels[n].serial)):
        k = kernels[name]
        if not k.is_kernel:
            continue
        print(
            f"| `{k.cls}.{k.name}` | {k.anchor} | {k.tasks} | {k.serial} | "
            f"{k.tasks + k.serial} | {k.cond_tasks} | {k.folded} | {k.ops} | {k.trans} | "
            f"{len(k.fields)} | {k.atomics} | {k.inner_ser} | {k.dscalars} |"
        )
    print()
    if args.fields:
        for name in sorted(kernels):
            k = kernels[name]
            print(f"{name}: {', '.join(sorted(k.fields))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

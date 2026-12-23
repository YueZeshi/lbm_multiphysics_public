"""serial_plan.py -- pure planning for the serialized test runner (no pytest).

Role:
    Decides *what* `scripts/run_tests_serialized.py` will run and *how many*
    processes may run at once: module discovery/dedupe, the conservative
    static-vs-Taichi classification, batch grouping, collect-only parsing and
    the hardware/thermal parallel-degree policy. Nothing here launches pytest.
Callers:
    ``scripts/run_tests_serialized.py`` (execution + CLI);
    ``tests/misc/test_serial_batch_plan.py``, ``tests/misc/test_select_tests_map.py``.

Keeping this layer separate is not cosmetic: every function is pure (paths and
numbers in, data out), so the policy can be gated on a machine without Taichi
or a GPU, and the runner file stays under the R18 size limit.
"""
from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"

# Paths that are not pytest test modules (dev scripts, docs, archives).
EXCLUDE_SUBDIRS = {"archive", "docs", "__pycache__", ".pytest_cache"}

# Runtime markers that force a module to keep its own subprocess (R60/R94).
# The first text-based version disqualified ANY `ti.` / `taichi` mention and
# wasted ~50 launches on source-inspection gates that quote kernel code but
# never run it. The AST version below looks only at real calls / decorators,
# while keeping a deliberately broad net for solver construction: a solver
# built through a helper (`FixedAMR2D(...)`, `LBM2DSolver(...)`, ...) is still
# caught wherever it appears in the AST. Solver-module imports stay isolated
# even without a visible call. False negatives cost a crash; false positives
# only cost one extra launch.
_SOLVER_IMPORT_PREFIXES = ("LBM.LBM2D", "LBM.LBM3D", "LBM.LBM_ax", "LBM.amr")
_SOLVER_CALLS = {
    "LBM2D", "LBM3D", "LBM_ax", "LBM2DSolver", "LBM3DSolver",
    "LBM2DAxialSolver", "make_solver", "FixedAMR2D", "FixedAMR3D",
    "FixedAMRAxial", "NestedAMR2D",
}


def _dotted(node: ast.AST) -> str:
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return ".".join(reversed(parts))


def discover_modules(root: Path) -> list[Path]:
    """Collect pytest test-module files under *root*, newest-first not required.

    Includes `test_*.py` / `*_test.py`; skips dirs in EXCLUDE_SUBDIRS and files
    that are clearly not test modules.
    """
    modules: list[Path] = []
    for p in sorted(root.rglob("*.py")):
        parts = p.relative_to(ROOT).parts
        if any(seg in EXCLUDE_SUBDIRS for seg in parts):
            continue
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            modules.append(p)
    return modules


def plan_modules(roots: list[str]) -> tuple[list[Path], list[str]]:
    """Resolve CLI path arguments to the deduped module list (no subprocesses).

    Pure so that `tests/misc/test_select_tests_map.py` can pin the plumbing that
    `scripts/select_tests.py --run` depends on: multi-target acceptance (argparse
    with `nargs="?"` rejected the selector's command line with exit 2) and
    dir-plus-member dedupe (running one module twice would double-count it in the
    timing profile the sweep tagging is derived from).
    """
    roots = roots or [str(TESTS)]             # nargs="*" gives [] when omitted
    modules: list[Path] = []
    seen: set[Path] = set()
    missing: list[str] = []
    for raw in roots:
        root = Path(raw)
        if not root.is_absolute():
            root = (ROOT / root).resolve()
        if root.is_file():
            found = [root]
        elif root.is_dir():
            found = discover_modules(root)
        else:
            missing.append(raw)
            continue
        for m in found:                       # keep first occurrence, drop dupes
            if m not in seen:
                seen.add(m)
                modules.append(m)
    return modules, missing


def is_static_module(path: Path) -> bool:
    """True when a module cannot build in-process Taichi state or a solver.

    Conservative on runtime state, permissive on prose: a `ti.init` quoted in
    an AST/source-inspection gate is harmless, a real `ti.init(...)` call is
    not. Unparseable or unreadable files and everything under tests/amr are
    isolated (R94). A module that only calls a Taichi-using *subprocess* is
    still static -- the child owns and tears down its own JIT state.
    """
    if "amr" in path.parts:
        return False
    try:
        src = path.read_text(encoding="utf-8", errors="replace")
        tree = ast.parse(src)
    except (OSError, SyntaxError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module and any(
            node.module == p or node.module.startswith(p + ".")
            for p in _SOLVER_IMPORT_PREFIXES
        ):
            return False
        if isinstance(node, ast.Call):
            name = _dotted(node.func)
            last = name.rsplit(".", 1)[-1]
            if (name.startswith("ti.") or name.startswith("taichi.")
                    or last in _SOLVER_CALLS or last.endswith("Solver")
                    or "AMR" in last):
                return False
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if any(_dotted(d).startswith(("ti.", "taichi."))
                   for d in node.decorator_list):
                return False
    return True


def plan_batches(modules: list[Path], batch_size: int) -> list[list[Path]]:
    """Group consecutive static modules; every Taichi/solver module stands alone.

    Order is preserved (within a batch and between batches), every module appears
    exactly once, and no batch of static modules exceeds *batch_size*. Batch size
    1 reproduces the original one-module-per-process behaviour exactly.
    """
    size = max(1, int(batch_size))
    batches: list[list[Path]] = []
    pending: list[Path] = []
    for m in modules:
        if is_static_module(m):
            pending.append(m)
            if len(pending) >= size:
                batches.append(pending)
                pending = []
        else:
            if pending:
                batches.append(pending)
                pending = []
            batches.append([m])
    if pending:
        batches.append(pending)
    return batches


def parse_collect_output(text: str) -> set[str]:
    """Module ids that have at least one *selected* test in `--collect-only -q`.

    Only lines looking like `tests/.../test_x.py::node` count -- warnings and
    the summary line are ignored. Returns repo-relative posix module ids.
    """
    out: set[str] = set()
    for line in text.splitlines():
        line = line.strip().replace("\\", "/")
        if line.startswith("tests/") and ".py::" in line:
            out.add(line.split("::", 1)[0])
    return out


def collect_selected_modules(roots: list[str], markexpr: str | None,
                             pytest_args: str) -> set[str] | None:
    """One collect-only subprocess; None on any trouble means 'do not filter'.

    Collection imports modules but does not run tests, so it is safe in one
    process (verified on this tree). A failed / unparseable pass must never
    silently drop test modules from the run.
    """
    cmd = [sys.executable, "-m", "pytest", *roots, "--collect-only", "-q"]
    if markexpr:
        cmd += ["-m", markexpr]
    if pytest_args:
        cmd += pytest_args.split()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True,
                              encoding="utf-8", errors="replace")
    except OSError:
        return None
    if proc.returncode not in (0, 5) or "ERROR" in proc.stdout:
        return None
    return parse_collect_output(proc.stdout)


def module_key(path: Path) -> str:
    """Repo-relative module id; falls back to the given path outside the repo."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def module_classname(path: Path) -> str:
    """pytest JUnit `classname` for a module (test classes add a `.Class` suffix)."""
    return module_key(path).replace("\\", "/")[:-3].replace("/", ".")


def auto_jobs(cores: int | None, available_gb: float | None, thermal_code: int,
              gpu_busy: bool, hard_cap: int = 4) -> tuple[int, list[str]]:
    """Decide how many batches may run concurrently, with one reason per cap.

    Pure so the policy is testable without a machine. Each input is a measured
    fact, never a guess:

    * CPU: leave half the cores free. Taichi CPU kernels are internally
      multi-threaded and many static gates spawn their own subprocesses, so
      cores//2 is where extra workers stop helping and start contending
      (R07: contention is what makes Taichi hang or crash).
    * RAM: 1.5 GB of headroom per worker. A Taichi module process peaks at a
      few hundred MB (the runner's premise is bounding that); 1.5 GB keeps
      the sum far below the preflight BLOCK line.
    * Thermal (R92): a BLOCK reading pins jobs to 1; a WARN reading caps at 2;
      a busy GPU caps at 1 (a running GPU leg still heats the shared box).
    * hard cap: beyond 4, per-process Taichi JIT + DLL contention outweighs
      the wall-clock gain on a 16 GB box.

    An unknown value is treated conservatively: no core count -> 1, unknown
    RAM -> 2.
    """
    reasons: list[str] = []
    cpu_cap = max(1, (cores or 2) // 2) if cores else 1
    reasons.append(f"cpu {cores if cores else 'unknown'} -> {cpu_cap}")
    ram_cap = 2 if available_gb is None else max(1, int(available_gb // 1.5))
    reasons.append(
        f"ram {available_gb if available_gb is not None else 'unknown'}GB -> {ram_cap}")
    thermal_cap = 1 if thermal_code >= 2 else 2 if thermal_code == 1 else hard_cap
    reasons.append(f"thermal code {thermal_code} -> {thermal_cap}")
    if gpu_busy:
        thermal_cap = 1
        reasons.append("gpu busy -> 1")
    jobs = max(1, min(cpu_cap, ram_cap, thermal_cap, hard_cap))
    reasons.append(f"cap {hard_cap} -> jobs={jobs}")
    return jobs, reasons


def _available_gb() -> float | None:
    """Free physical memory in GB, or None when the platform will not say."""
    try:
        import psutil  # optional dependency, already used by thermal_guard
    except ImportError:
        return None
    try:
        return psutil.virtual_memory().available / (1024 ** 3)
    except Exception:  # noqa: BLE001 - a broken probe must not stop the suite
        return None


def resolve_jobs(raw: str) -> tuple[int, list[str]]:
    """`-j N` passes through; `-j auto` reads cores, RAM and the thermal guard."""
    if str(raw).strip().lower() != "auto":
        return max(1, int(raw)), [f"explicit -j {raw}"]
    import os

    cores = os.cpu_count()
    avail = _available_gb()
    thermal_code, gpu_busy = 0, False
    try:
        sys.path.insert(0, str(ROOT / "src"))
        from LBM.run.thermal_guard import read_reading, thermal_verdict
        reading = read_reading()
        thermal_code, _reasons, _suggest = thermal_verdict(reading)
        util = reading.gpu_util_pct
        gpu_busy = util is not None and util >= 50.0
    except Exception as exc:  # noqa: BLE001 - no guard is not a BLOCK, but say so
        thermal_code = 1
        print(f"[jobs] thermal guard unavailable ({exc}) -> treated as WARN",
              file=sys.stderr)
    jobs, reasons = auto_jobs(cores, avail, thermal_code, gpu_busy)
    return jobs, reasons

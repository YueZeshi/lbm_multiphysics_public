"""代码 → 公式 抽取器（公式优先审计的常驻仪器）。

动机（用户 裁定的方法）：审一个数值格式最省力的判据不是逐行读码，
而是把核内算术转写成**闭式更新式**，再对式子审计——是否简洁、格式是否成立、
守恒是否精确、同一角色在三个求解器里是不是同一道算术。人工转写会漏项、
且公式表随重构过期；本仪器按 `ROLE` 词表从 AST 直接生成公式底稿（可重跑），
人工判读只做物理。读数 = 。

用法：
    .venv/Scripts/python.exe scripts/experiments/extract_kernel_formulas.py dump [file ...]
    .venv/Scripts/python.exe scripts/experiments/extract_kernel_formulas.py census
    .venv/Scripts/python.exe scripts/experiments/extract_kernel_formulas.py shapes [ROLE ...]
    ... diff A.py B.py            # 两文件的同一角色是否同一道算术
    ... compare dir1 dir2          # 两棵树的角色覆盖率（合并门用）
    ... --json                     # 机器可读输出

设计约束：
- 纯 stdlib，不导入 LBM/Taichi ⇒ 零 JIT、可进默认测试道（`tests/misc/`）。
- 角色判定同时读**函数名**与**赋值目标名**，并继承外层函数角色 ⇒ 融合核
  （`_ab_fluid_point` 一处含平衡态+源+流送）不会因函数名单义而漏项。
- 形状签名保留**常数**、抹掉**变量名**：`w*(1+3eu)` 与 `w*(1+3e·u)` 同形，
  `1/6` vs `1.95` 异形。跨格式「同一角色不同算式」因此可机读。
- 词表只增不删；删项会让某一侧的角色读数凭空归零（口径死亡），
  活性自检腿会红。

两处**已知失明**（读表前必须知道，否则会把 0 当成「不存在」）：
1. 形状签名把叶子（Name/Attribute/Subscript）一律折成 `<v>` ⇒ `w[q]` 与 `w_q`
   同形（这是跨格式比对想要的），代价 = 格位算术 `H1(k)` vs `H1(k+1)` 不可分辨；
   要看那一层用 `dump`（它保留逐字表达式）。
2. 角色按**函数名 + 赋值目标名**判定 ⇒ 融合核内部的角色（如写在
   `ab_step_fluid` 里的轴面折叠）继承容器角色；且 2D/3D 的换热/辐射/化学
   共写同一个 `*_dS` 累加器 ⇒ 三者在 census 里合并成一条
   （这条失明本身是判读，见报告 §4.4）。
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

REPO = Path(__file__).resolve().parents[2]
SRC = REPO / "src" / "LBM"

# Windows 控制台缺省按 gbk 解码，本仪器的表头/说明是 UTF-8（AGENTS 已记载
# 「捕获子进程输出必须显式 utf-8」这条环境坑）。
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEFAULT_FILES = [
    "LBM2D/_flow.py", "LBM2D/_collision.py", "LBM2D/_step_sources.py",
    "LBM2D/_boundary.py", "LBM2D/_bchandler.py", "LBM2D/_evolution.py",
    "LBM3D/_evolution.py", "LBM3D/_collision.py", "LBM3D/_slbm.py",
    "LBM3D/_bchandler.py", "LBM3D/_boundary.py", "LBM3D/_step_sources.py",
    # `LBM_ax/_step_sources.py` was added and its absence had been
    # silently costing the whole cross-format table its ax column: the scalar
    # layer moved out of `_flow.py` into this module on
    # (AxialScalarSolver, 30 methods / 1943 lines), and a role that lives only
    # there -- `face-exchange-accounting`, i.e. the per-link cylindrical FV
    # bookkeeping that has NO 2D/3D counterpart -- then scanned to zero rows.
    # The red leg `test_face_exchange_accounting_is_ax_only` read `fmts=set()`
    # and the first suspicion recorded was ROLE_RULES losing the pattern.  The
    # pattern was fine; the FILE LIST had not followed the move.  Standing rule:
    # this list is symmetric across formats by module role (tests/misc/
    # test_extract_kernel_formulas.py enforces it), because a role that is not
    # scanned looks exactly like a role that does not exist.
    "LBM_ax/_flow.py", "LBM_ax/_collision.py", "LBM_ax/_slbm.py",
    "LBM_ax/_step_sources.py", "LBM_ax/_evolution.py",
    "LBM_ax/_chemical.py",
    # 2D/3D chemical modules joined the same list on: their species
    # equilibrium (`geq5` on D2Q5, `geq7` on D3Q7) was the only equilibrium
    # construction in the repo that the role table could not see, so the
    # equilibrium row compared ax against "nothing" for the species field.
    # `LBM_ax/_evolution.py` carries `pyro_inject_and_reset_scalar_G`,
    # `swap_flow_and_scalar_G` and `refresh_evolution_fields` -- real
    # pipeline arithmetic, and the 2D/3D counterparts are scanned.
    "LBM2D/_chemical.py", "LBM3D/_chemical.py",
    "common/_eq.py", "common/_ibm.py",
    "common/_reaction_base.py", "common/_thermal_base.py",
]

# ── ROLE 词表（有序 = 判定优先级；名字规则先于目标规则）─────────────────────
ROLE_RULES: list[tuple[str, str]] = [
    # (regex on function/assign-target name, ROLE)
    (r"storage|init_flow|init_kernel|_seed|seed_", "storage-convention"),
    (r"geq|feq|equilibri|invar", "equilibrium"),
    (r"_substep_face_flux|face_flux|F_des|gamma_|delta_h", "face-exchange-accounting"),
    (r"substep|subcycle|_dlu|d_lu", "subcycle"),
    (r"diffusivity|thermal_diff|_solid_k|conductivity", "diffusivity-model"),
    (r"mrt_|collide_mrt|_wall_mrt|mrt_source", "collision-mrt"),
    (r"collide|relax|omega|_bgk", "collision-bgk"),
    (r"source|_src\b", "source"),
    (r"darcy|forchheimer|drag|acceleration|_ext_acc|perm\b", "acceleration-drag"),
    (r"force_weight|guo_factor|guo_margin|guo_half", "force-injection-weight"),
    (r"macro|_readout|recover", "macro-recovery"),
    (r"stream", "streaming"),
    (r"axis|_axial.*closure|specular", "axis-closure"),
    (r"wall|_nee|_neeb|bounce|bouzidi|regularized|_bc_|boundary|stamp|reseed|_open_z",
     "boundary-closure"),
    (r"radiation|rosseland|emissivity", "source-injection-radiation"),
    (r"exchange", "source-injection-exchange"),
    (r"chem|reaction|drho|dS\b|enthalp|pyro", "source-injection-chemistry"),
    (r"normalize|Trange|v_scale|v_ref", "trange-normalization"),
]

# 归一化时保留的物理常数（其余数值一律折叠成 <num>，避免 f32 字面量噪声分裂形状）
SIGNIFICANT_CONSTANTS = {
    0.5, 1.5, 3.0, 4.5, 6.0, 9.0, 2.0, 4.0, 1.0 / 6.0, 1.0 / 3.0, 2.0 / 3.0,
    1.0 / 12.0, 1e-12, 1e-6, 1.05, 1.8, 1.95, 0.05, 0.3,
}

TARGET_TOKENS: list[tuple[str, str]] = [
    (r"^(f_comp|F_comp|G_comp|G_buffer|u_slbm)", "streaming"),
    (r"^[GgFf]eq|invar", "equilibrium"),
    (r"\bdS\b|drho", "source-injection-chemistry"),
    (r"^rho$|^v$|^v_raw|^macro", "macro-recovery"),
    (r"tau|omega|s_mrt", "collision"),
    (r"BC|bc_|_val", "boundary-closure"),
    (r"_H$|H_dst|H_src|F_des|gamma", "face-exchange-accounting"),
]

_TAO_DECORATORS = {"kernel", "func", "taichi.kernel", "taichi.func"}


def _decorator_names(node: ast.FunctionDef) -> set[str]:
    names = set()
    for dec in node.decorator_list:
        if isinstance(dec, ast.Name):
            names.add(dec.id)
        elif isinstance(dec, ast.Attribute):
            names.add(dec.attr)
        elif isinstance(dec, ast.Call):
            f = dec.func
            if isinstance(f, ast.Name):
                names.add(f.id)
            elif isinstance(f, ast.Attribute):
                names.add(f.attr)
    return names


def is_taichi_func(node: ast.FunctionDef) -> bool:
    return bool(_decorator_names(node) & {"kernel", "func"})


def _match_role(token: str) -> str | None:
    for pattern, role in ROLE_RULES:
        if re.search(pattern, token, flags=re.I):
            return role
    return None


def role_of(fn_name: str, target: str = "", extra: str = "") -> str:
    """函数名 → 赋值目标名 → 附加文本（如 if 条件）；都落空返回 unclassified。"""
    for text in (fn_name, target, extra):
        if text and (_r := _match_role(text)):
            return _r
    for pattern, role in TARGET_TOKENS:
        if target and re.search(pattern, target):
            return role
    return "unclassified"


def _target_names(target: ast.expr) -> list[str]:
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, ast.Attribute):
        return [target.attr]
    if isinstance(target, ast.Call):
        # `ti.static(self.f_comp[LR[q]])[ip] = fq` 是仓内流送写的常见形态：
        # 不展开 ti.static 就会把目标解析成空 ⇒ 流送角色漏账、只剩 unclassified。
        # 注意 `ti.static` 是 **Attribute**（不是 Name），两种写法都得认。
        fn = target.func
        fname = (fn.id if isinstance(fn, ast.Name)
                 else fn.attr if isinstance(fn, ast.Attribute) else "")
        if fname == "static" and target.args:
            return _target_names(target.args[0])
        return _target_names(fn)
    if isinstance(target, ast.Subscript):
        return _target_names(target.value)
    if isinstance(target, (ast.Tuple, ast.List)):
        out = []
        for el in target.elts:
            out.extend(_target_names(el))
        return out
    return []


def shape_signature(node: ast.expr) -> str:
    """保常数、抹变量名的结构串 —— 同一道算术的两种写法必须同形。"""
    parts: list[str] = []

    def walk(n: ast.AST) -> None:
        if isinstance(n, ast.Constant):
            v = n.value
            if isinstance(v, bool):
                parts.append("bool")
            elif isinstance(v, (int, float)):
                parts.append("<num>" if float(v) not in SIGNIFICANT_CONSTANTS
                             else repr(float(v)))
            elif isinstance(v, str):
                parts.append(f"<str:{v}>")
            else:
                parts.append("<num>")
            return
        if isinstance(n, (ast.Name, ast.Attribute, ast.Subscript)):
            # 叶子里下标是**记账细节**而非算式结构：`w[q]` 与 `w_q`、
            # `F_comp[k][ip]` 与 `f[q]` 必须同形，否则跨格式 diff 全是拼写假报。
            # 代价 = 格位算术（`k` vs `k+1`）在本层不可分辨，要看那一层用 `dump`。
            parts.append("<v>")
            return
        if isinstance(n, ast.Call):
            fn = n.func
            name = fn.id if isinstance(fn, ast.Name) else (
                fn.attr if isinstance(fn, ast.Attribute) else "<call>")
            if name in {"static", "max", "min", "exp", "log", "sqrt", "pow",
                        "abs", "cast", "length", "dot", "norm", "tan",
                        "grouped", "ndrange"}:
                parts.append(f"{name}(")
                for arg in n.args:
                    walk(arg)
                    parts.append(",")
                parts.append(")")
            else:
                # 未知的被调函数保留**函数名**（抹掉所属对象）：`self.perm(e)` 与
                # `lbm.perm(e)` 同形，但 `perm(e)` 与 `ergun(e)` 必须异形。
                parts.append(f"f({name}(")
                for arg in n.args:
                    walk(arg)
                    parts.append(",")
                parts.append("))")
            return
        if isinstance(n, ast.BinOp):
            parts.append(f"({type(n.op).__name__}")
            walk(n.left), walk(n.right)
            parts.append(")")
            return
        if isinstance(n, ast.UnaryOp):
            parts.append(f"[{type(n.op).__name__}")
            walk(n.operand)
            parts.append("]")
            return
        if isinstance(n, ast.Compare):
            parts.append("<cmp(")
            walk(n.left)
            for c in n.comparators:
                parts.append(",")
                walk(c)
            parts.append(")")
            return
        if isinstance(n, ast.BoolOp):
            parts.append("<boolop(")
            for v in n.values:
                walk(v)
                parts.append(",")
            parts.append(")")
            return
        if isinstance(n, (ast.Tuple, ast.List)):
            parts.append("(")
            for el in n.elts:
                walk(el)
                parts.append(",")
            parts.append(")")
            return
        # 其余（IfExp、Starred、Slice…）递归子节点
        for child in ast.iter_child_nodes(n):
            walk(child)

    walk(node)
    return "".join(parts)


class Extractor(ast.NodeVisitor):
    def __init__(self, path: Path) -> None:
        self.path = path
        self.rows: list[dict[str, Any]] = []
        self._stack: list[str] = []

    # -- helpers -----------------------------------------------------------
    def _fn(self) -> str:
        return self._stack[-1] if self._stack else "<module>"

    def _emit(self, kind: str, lineno: int, target: str, expr: str,
              shape: str, note: str = "", extra: str = "") -> None:
        self.rows.append({
            "file": self._label(),
            "func": self._fn(), "role": role_of(self._fn(), target, extra),
            "kind": kind, "line": lineno, "target": target,
            "expr": expr, "shape": shape, "note": note,
        })

    def _label(self) -> str:
        """相对 src/LBM 的路径；仓外文件（合成夹具、git-archive 隔离树）退回末两段。"""
        try:
            return str(self.path.relative_to(SRC)).replace("\\", "/")
        except ValueError:
            return f"{self.path.parent.name}/{self.path.name}"

    # -- traversal ---------------------------------------------------------
    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:  # noqa: N802
        if not is_taichi_func(node):
            return
        self._stack.append(node.name)
        self.generic_visit(node)
        self._stack.pop()

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        names = [n for t in node.targets for n in _target_names(t)]
        target = "|".join(names)
        self._emit("assign", node.lineno, target, ast.unparse(node.value),
                   shape_signature(node.value))
        self.generic_visit(node)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:  # noqa: N802
        target = "|".join(_target_names(node.target))
        shape = shape_signature(node.value)
        self._emit("augassign", node.lineno, target,
                   f"{target} {type(node.op).__name__}= {ast.unparse(node.value)}",
                   f"({type(node.op).__name__}"
                   f",{shape})")
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:  # noqa: N802
        cond = ast.unparse(node.test)
        static = "ti.static" in cond
        names = _target_names(ast.parse(cond).body[0].value) if _safe(cond) else []
        target = "|".join(names)
        self._emit("gate", node.lineno, target, f"if {cond}",
                   f"if({shape_signature(node.test)})",
                   note="static" if static else "runtime", extra=cond)
        self.generic_visit(node)

    def visit_Return(self, node: ast.Return) -> None:  # noqa: N802
        if node.value is None:
            self.generic_visit(node)
            return
        self._emit("return", node.lineno, "<ret>", ast.unparse(node.value),
                   shape_signature(node.value))
        self.generic_visit(node)


def _safe(cond: str) -> bool:
    try:
        ast.parse(cond)
    except SyntaxError:
        return False
    return True


def extract_file(path: Path) -> list[dict[str, Any]]:
    tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    ex = Extractor(path)
    ex.visit(tree)
    return ex.rows


def extract(files: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for f in files:
        if f.is_file():
            rows.extend(extract_file(f))
    return rows


def default_paths() -> list[Path]:
    out = []
    for rel in DEFAULT_FILES:
        p = SRC / rel
        if p.is_file():
            out.append(p)
    return out


# ── 子命令 ────────────────────────────────────────────────────────────────
def cmd_dump(args) -> int:
    files = [Path(a) for a in args.files] or default_paths()
    rows = extract(files)
    if args.json:
        print(json.dumps(rows, ensure_ascii=False))
        return 0
    by_file: dict[str, list] = defaultdict(list)
    for r in rows:
        by_file[r["file"]].append(r)
    for file in sorted(by_file):
        print(f"\n=== {file} ===")
        cur = None
        for r in sorted(by_file[file], key=lambda x: x["line"]):
            head = f"{r['role']}"
            if head != cur:
                print(f"\n[{head}]")
                cur = head
            flag = " ti.static" if r["note"] == "static" else ""
            print(f"  {r['func']}:{r['line']:<5} {r['kind']:<9} "
                  f"{r['target']} <- {r['expr'][:110]}{flag}")
    print(f"\n# total {len(rows)} formula rows from {len(by_file)} files")
    return 0


def cmd_census(args) -> int:
    files = [Path(a) for a in args.files] or default_paths()
    rows = extract(files)
    per_fmt: dict[str, dict[str, int]] = defaultdict(Counter)
    for r in rows:
        fmt = r["file"].split("/")[0]
        per_fmt[fmt][r["role"]] += 1
    roles = sorted({r["role"] for r in rows})
    fmts = sorted(per_fmt)
    width = max(len(r) for r in roles) + 2
    print(f"{'ROLE':<{width}}  " + "  ".join(f"{f:>14}" for f in fmts))
    missing = []
    for role in roles:
        counts = [per_fmt[f].get(role, 0) for f in fmts]
        print(f"{role:<{width}}  " + "  ".join(f"{c:>14d}" for c in counts))
        if 0 in counts and max(counts) >= args.min_count:
            absent = [f for f, c in zip(fmts, counts, strict=True) if c == 0]
            missing.append((role, absent, max(counts)))
    print("\n# 角色只在部分格式存在（候选「同一角色不同实现 / 某格式缺位」）：")
    for role, absent, n in missing:
        print(f"  {role:<30} 缺席={absent} 存在侧行数={n}")
    if args.json:
        print(json.dumps({f: dict(per_fmt[f]) for f in fmts}, ensure_ascii=False))
    return 0


def cmd_shapes(args) -> int:
    roles = [r for r in args.roles if not r.endswith(".py")]
    files = [Path(a) for a in list(args.files)
             + [r for r in args.roles if r.endswith(".py")]] or default_paths()
    rows = extract(files)
    groups: dict[tuple[str, str], set] = defaultdict(set)
    for r in rows:
        if roles and r["role"] not in roles:
            continue
        fmt = r["file"].split("/")[0]
        groups[(r["role"], fmt)].add(r["shape"])
    for (role, fmt), shapes in sorted(groups.items()):
        print(f"\n[{role} / {fmt}] {len(shapes)} 个不同算式形状")
        for s in sorted(shapes)[: args.max_shapes]:
            print(f"   {s[:150]}")
    return 0


def cmd_diff(args) -> int:
    a_rows, b_rows = extract([Path(args.a)]), extract([Path(args.b)])
    a_map = defaultdict(list)
    b_map = defaultdict(list)
    for r in a_rows:
        a_map[r["role"]].append(r["shape"])
    for r in b_rows:
        b_map[r["role"]].append(r["shape"])
    roles = sorted(set(a_map) | set(b_map))
    print(f"{'ROLE':<32}  A shapes  B shapes  共同  仅A  仅B")
    asym = 0
    for role in roles:
        la, lb = a_map[role], b_map[role]
        sa, sb = set(la), set(lb)
        common, only_a, only_b = len(sa & sb), len(sa - sb), len(sb - sa)
        mark = ("  <-- 同一角色两侧都有、算式形状零交集（候选「各写一遍」）"
                if la and lb and common == 0 and role != "unclassified" else "")
        if mark:
            asym += 1
        print(f"{role:<32} {len(sa):>8} {len(sb):>9} {common:>6} {only_a:>5} "
              f"{only_b:>5}{mark}")
    print(f"\n# 两侧都有该角色但算式形状零交集的角色数 = {asym}")
    return 0


def cmd_compare(args) -> int:
    def roles_of(root: Path) -> dict[str, set]:
        out = defaultdict(set)
        for p in sorted(root.rglob("*.py")):
            try:
                for r in extract_file(p):
                    out[r["role"]].add(r["file"])
            except SyntaxError:
                continue
        return dict(out)

    left, right = roles_of(Path(args.dir_a)), roles_of(Path(args.dir_b))
    # `unclassified` 是桶不是角色：让它参与覆盖率比对会产出假信号
    # （一侧多/少一条未分类行 ≠ 该角色的实现被搬走）。
    roles = sorted((set(left) | set(right)) - {"unclassified"})
    ok = True
    for role in roles:
        in_a, in_b = role in left, role in right
        if in_a != in_b:
            ok = False
            print(f"ONLY-{'A' if in_a else 'B'} {role}: "
                  f"{sorted(left.get(role, []) or right.get(role, []))[:6]}")
    print(f"{'SAME' if ok else 'DIFF'}  roles A={len(set(left) - {'unclassified'})} "
          f"B={len(set(right) - {'unclassified'})}")
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", action="store_true")
    sub = ap.add_subparsers(dest="cmd")
    d = sub.add_parser("dump")
    d.add_argument("files", nargs="*")
    d.set_defaults(func=cmd_dump)
    c = sub.add_parser("census")
    c.add_argument("files", nargs="*")
    c.add_argument("--min-count", type=int, default=3,
                   help="忽略行数低于该值的角色（默认 3，避开词表噪声）")
    c.set_defaults(func=cmd_census)
    s = sub.add_parser("shapes")
    s.add_argument("roles", nargs="*",
                   help="只看这些 ROLE；给出以 .py 结尾的项则当作文件列表")
    s.add_argument("--files", nargs="*", default=[])
    s.add_argument("--max-shapes", type=int, default=12)
    s.set_defaults(func=cmd_shapes)
    x = sub.add_parser("diff")
    x.add_argument("a")
    x.add_argument("b")
    x.set_defaults(func=cmd_diff)
    y = sub.add_parser("compare")
    y.add_argument("dir_a")
    y.add_argument("dir_b")
    y.set_defaults(func=cmd_compare)
    return ap


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = build_parser()
    args = ap.parse_args(argv)
    if not getattr(args, "func", None):
        args = ap.parse_args(argv + ["census"])
    if not hasattr(args, "files"):
        args.files = []
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

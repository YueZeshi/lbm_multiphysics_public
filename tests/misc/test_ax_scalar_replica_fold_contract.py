"""ax 标量「邻居复制体 vs 真实碰撞」契约门（无 JIT、纯 AST、默认道）。

背景（ 审计，B1）：

标量面通量闭合用 `_nb_exchange_q1` 在**不跨格耦合**的前提下复制左邻居的碰撞后
q1 槽，让逐链路记账精确。该复制体带一个「负 population 折零」步骤，但**真实碰撞
`_ab_scalar_collide` 的折叠是按 `ti.static(is_specie)` 门控的**——温度场符号无约束
（ 裁决），**从不折叠**。于是温度面上复制体把邻居真正投送的负值报成 0，
账面 `delta` 恰好差掉被丢弃的量；而且这道折叠等于在闭合内部把 刚从碰撞里
删掉的「把冷异常整流成净加热」机制又请了回来。

修复 = 把复制体的折叠门控到物种族。`uncapped` 形参在三个调用点上恒等于
`not is_specie`（TF 传 True、TS 传 True、species 传 False），所以不需要新参数。

本门钉死三件事，任一被改回即变红：
  1. `_nb_exchange_q1` 的 `H1 < 0.0` 折叠必须被 `ti.static(not uncapped)` 包住；
  2. `_ab_scalar_collide` 的真实折叠必须仍被 `ti.static(is_specie)` 包住；
  3. 三处调用点的 `uncapped` 实参必须是常量，且恰为两 True（TF/TS）一 False（species）。
"""
import ast
import pathlib
import re

import pytest

_SRC = pathlib.Path(__file__).resolve().parents[2] / "src" / "LBM" / "LBM_ax" / (
    "_step_sources.py"
)
_TREE = ast.parse(_SRC.read_text(encoding="utf-8"))

# `_nb_exchange_q1(self, ni, nj, S_nb, u_nb, tau_nb, dS_nb, field_g, r_nb,
#                  use_rho, rho, uncapped, s_mrt)` -> `uncapped` is args[10]
UNCAPPED_ARG_INDEX = 10
EXPECTED_CALLER_FLAGS = {True, True, False}  # TF, TS, species


def _func(name: str):
    for node in ast.walk(_TREE):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"function {name!r} not found in {_SRC}")


def _is_test(node: ast.AST, dotted: str) -> bool:
    """True if `node` is exactly the expression `dotted` (e.g. ti.static(is_specie))."""
    expr = ast.unparse(node).replace(" ", "")
    return expr == dotted.replace(" ", "")


def _fold_guards(func: ast.FunctionDef) -> list:
    """For every negative-population fold in `func`, the chain of enclosing
    `If` tests that guard it (outermost first).

    Walking with an explicit guard stack is the only correct way to ask "is
    this fold conditional?".  A naive `ast.walk` sees the inner
    `if H1 < 0.0: H1 = 0.0` node itself and cannot tell whether it sits
    inside a `ti.static(...)` guard or stands alone — and that mistake made
    this gate report a false red on its own first run.
    """
    found = []

    def visit(node, guards):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If):
                here = guards + [child.test]
                src = ast.unparse(child).replace(" ", "")
                if ((_is_test(child.test, "H1<0.0") and "H1=0.0" in src)
                        or (_is_test(child.test, "H_collided[q]<0.0")
                            and "H_collided[q]=0.0" in src)):
                    found.append(here)
                visit(child, here)
            else:
                visit(child, guards)

    visit(func, [])
    return found


def _uncapped_call_flags():
    """Every `_nb_exchange_q1(...)` call site's `uncapped` positional constant."""
    out = []
    for node in ast.walk(_TREE):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and fn.attr == "_nb_exchange_q1":
            out.append(node)
    return out


def test_replica_fold_is_gated_on_species():
    """B1: the replica must not fold temperature populations."""
    chains = _fold_guards(_func("_nb_exchange_q1"))
    assert chains, "_nb_exchange_q1 has no negative-population fold at all"
    gated = [c for c in chains
             if any(_is_test(t, "ti.static(not uncapped)") for t in c)]
    assert gated, (
        "_nb_exchange_q1's negative-population fold is no longer gated on "
        "`ti.static(not uncapped)`. The replica would once again report 0 where "
        "the temperature neighbour actually delivered a negative value, and the "
        "per-link booking delta would be short by exactly the discarded amount."
    )


def test_replica_fold_is_not_unconditional():
    """B1 active leg: an UNGATED fold (the pre-fix shape) must be rejected."""
    chains = _fold_guards(_func("_nb_exchange_q1"))
    assert chains, "_nb_exchange_q1 has no negative-population fold at all"
    bare = [c for c in chains if not any("static" in ast.unparse(t) for t in c)]
    assert not bare, (
        "_nb_exchange_q1 folds unconditionally again (a bare `if H1 < 0.0: "
        "H1 = 0.0` with no ti.static guard). That is the pre-B1 shape."
    )


def test_real_collide_still_folds_species_only():
    """The real collide's own gate must stay `ti.static(is_specie)`."""
    chains = _fold_guards(_func("_ab_scalar_collide"))
    assert chains, "_ab_scalar_collide has no negative-population fold at all"
    gated = [c for c in chains
             if any(_is_test(t, "ti.static(is_specie)") for t in c)]
    assert gated, (
        "_ab_scalar_collide no longer gates its negative-population fold on "
        "`ti.static(is_specie)`; temperature fields are sign-unconstrained by "
        "the 2026-09-22 ruling and must not be rectified."
    )


def test_uncapped_is_constant_and_complementary_at_every_call_site():
    """`uncapped` must be a literal at every call site: 2x True (TF, TS), 1x False."""
    calls = _uncapped_call_flags()
    assert len(calls) == 3, (
        f"expected 3 `_nb_exchange_q1` call sites (TF, TS, species), found "
        f"{len(calls)}. The flag's meaning depends on this set being complete."
    )
    flags = set()
    for call in calls:
        args = call.args
        assert len(args) > UNCAPPED_ARG_INDEX, (
            f"call site at line {call.lineno} passes only {len(args)} positional "
            f"args; `uncapped` is positional #{UNCAPPED_ARG_INDEX}"
        )
        arg = args[UNCAPPED_ARG_INDEX]
        assert isinstance(arg, ast.Constant) and isinstance(arg.value, bool), (
            f"call site at line {call.lineno} passes a non-literal `uncapped` "
            f"({ast.unparse(arg)}). It must be a compile-time bool, because the "
            "replica's fold dispatch keys off it."
        )
        flags.add(arg.value)
    assert flags == EXPECTED_CALLER_FLAGS, (
        f"expected the caller flags to be {sorted(EXPECTED_CALLER_FLAGS)} "
        f"(TF=True, TS=True, species=False) so that `uncapped == not is_specie`; "
        f"found {sorted(flags)}."
    )


_RESOLUTION_MARKERS = ("fixed", "FIXED", "resolved", "RESOLVED",
                       "falsified", "retired")
# The unfixed banner itself contains the word "fixed" ("NOT yet fixed"), so a
# naive substring search scores the shipped defect as its own resolution -- which
# is exactly what the first version of this probe did.
_UNFIXED_BANNER = re.compile(r"not\s+yet\s+fixed", re.IGNORECASE)


def _advertises_unfixed_defect(doc: str) -> bool:
    """True when a docstring advertises a defect it does not also resolve.

    `_nb_exchange_q1` carried a "KNOWN DEFECT ... NOT yet fixed" header for
    weeks AFTER the code below it was fixed — both statements landed in the
    same commit (2fac4f53), so the file contradicted ITSELF and nothing in the
    test surface could see it.  Every other leg in this module reads the AST,
    which is blind to prose by construction; this one reads the prose, which is
    blind to the AST.  Neither alone is enough, and the repo has been bitten by
    each in turn.
    """
    if "known defect" not in doc.lower():
        return False
    without_banner = _UNFIXED_BANNER.sub("", doc)
    return not any(m in without_banner for m in _RESOLUTION_MARKERS)


def test_the_replica_docstring_does_not_advertise_an_unfixed_defect():
    doc = ast.get_docstring(_func("_nb_exchange_q1")) or ""
    assert not _advertises_unfixed_defect(doc), (
        "_nb_exchange_q1's docstring still advertises an unfixed defect. The "
        "contract legs above say the gate is in place, so on this reading the "
        "PROSE is the stale part — fix the docstring, not the gate.")


@pytest.mark.parametrize("doc,expected", [
    ("KNOWN DEFECT (2026-09-30 audit; NOT yet fixed)", True),
    ("KNOWN DEFECT -- not yet fixed, and the code below the fold is fixed in "
     "2fac4f53", False),
    ("KNOWN DEFECT ... both landed in commit 2fac4f53, "
     "which had already falsified the header", False),
    ("Replica of the neighbour's post-collision q1.", False),
])
def test_the_unfixed_defect_probe_discriminates(doc, expected):
    """Teeth: the probe must fire on the exact string that shipped, and not
    on the two shapes it must ignore."""
    assert _advertises_unfixed_defect(doc) is expected


@pytest.mark.parametrize("name", ["_nb_exchange_q1", "_ab_scalar_collide"])
def test_scanner_has_teeth(name):
    """Liveness: the scanner must find the fold guards it claims to look for.

    NOTE: `ast.unparse` renders binary operators WITH surrounding spaces
    ("H1 < 0.0"), so every textual probe here must strip spaces first — the
    first run of this gate failed on exactly that.
    """
    fn = _func(name)
    src = ast.unparse(fn).replace(" ", "")
    assert "<0.0" in src, f"{name} has no negative-population fold to guard"
    assert _fold_guards(fn), f"{name}: fold exists but the guard walker found none"
    guards = [
        ast.unparse(n.test)
        for n in ast.walk(fn)
        if isinstance(n, ast.If) and "static" in ast.unparse(n.test)
    ]
    assert guards, f"{name} has no ti.static dispatch to check"

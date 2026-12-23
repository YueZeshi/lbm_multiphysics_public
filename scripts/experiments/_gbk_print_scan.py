"""扫判据台「会打到控制台」的字符串字面量是否 GBK 可编。

为什么要有这支工具：Windows 原生控制台按 locale（gbk）编码 stdout，判据台里
一个 `⇒` / `²` 就让整条命令 UnicodeEncodeError 而死——判据必须**一键可复现**、
不吃 `PYTHONIOENCODING`（AGENTS「两条环境级纪律」之一）。

口径（AST，不是行匹配）：只查真正会进 stdout/stderr 的字面量——
``print(...)`` 的每个实参、``help=`` / ``description=`` 关键字（argparse 会把它们
打进 ``--help``）、以及 ``sys.exit`` / ``raise`` 的字符串。模块/函数 docstring
**不查**（它们不打印，除非显式 ``--help`` 打到 description 那半，已由
``description=__doc__`` 的调用侧覆盖）。

局限（如实登记）：只能判字面量；运行时拼进变量的字符（如场名、公式串）扫不到。

**为什么口径停在 print/raise 而不是把 assert 消息也扫进来**（ 实测，
不是推测）：本工具的致命场景是**独立判决台直接 print** —— 那走 Python 自己的
stdout，编码 = locale（本机 gbk），一个 `⇒` 就 `UnicodeEncodeError` 而死，
且死在全部计算跑完之后（AGENTS 记过的那次代价最坏的形态）。
而 **pytest 捕获下的** assert / pytest.fail 消息不一样：实测（写一条
`assert 1 == 2, "...⇒..."` 的腿，父进程 `sys.stdout.encoding == gbk`，
不加 `PYTHONIOENCODING`）⇒ pytest 照常报出该消息并以 `\u21d2` 形式回显，
**退出码就是断言失败本身，不崩**。所以把 assert 消息算进「致命」口径会一次点亮
仓内十几处（`tests/axisym/test_ax_strict_multiphysics_conservation.py` 单文件 10 处）
却对应不到任何失败模式 —— 那是造出一类假红。
判据：**新增扫描形态之前先证明它有失败模式**；本仓同族规矩是
「门出绿判据之前先问它读到了东西」的反向使用 —— 门报警之前也要问它报的是不是代价。

用法：
    .venv/Scripts/python.exe scripts/experiments/_gbk_print_scan.py FILE [FILE...]
退出码 = 不可编的行数（0 = 全部干净）。输出纯 ASCII。
"""
import ast
import sys
from pathlib import Path

# argparse / 异常 / 退出消息里同样会进控制台的关键字名
_CONSOLE_KEYWORDS = {"help", "description", "epilog"}
_CONSOLE_FUNCS = {"print", "pprint"}


def _ungbk_chars(text: str) -> str:
    bad = []
    for ch in text:
        try:
            ch.encode("gbk")
        except (UnicodeEncodeError, UnicodeDecodeError):
            bad.append(f"\\u{ord(ch):04x}")
    return "".join(bad)


def _console_strings(tree: ast.Module) -> list[tuple[int, str]]:
    """返回 (行号, 字面量) —— 所有可达控制台的字符串常量。"""
    out: list[tuple[int, str]] = []

    def collect(node: ast.AST) -> None:
        for sub in ast.walk(node):
            if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                out.append((sub.lineno, sub.value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fname = fn.id if isinstance(fn, ast.Name) else getattr(fn, "attr", "")
            if fname in _CONSOLE_FUNCS:
                for a in node.args:
                    collect(a)
            for kw in node.keywords:
                if kw.arg in _CONSOLE_KEYWORDS:
                    collect(kw.value)
        elif isinstance(node, ast.Raise):
            if node.exc is not None:
                collect(node.exc)
    return out


def scan(path: Path) -> list[tuple[int, str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits = []
    for lineno, text in _console_strings(tree):
        bad = _ungbk_chars(text)
        if bad:
            hits.append((lineno, bad, text))
    return hits


def main() -> int:
    total = 0
    for arg in sys.argv[1:]:
        p = Path(arg)
        hits = scan(p)
        total += len(hits)
        if hits:
            print(f"{p.name}: {len(hits)} non-GBK console string(s)")
            for lineno, bad, text in hits:
                print(f"  L{lineno}: {bad}   |{ascii(text[:100])}|")
        else:
            print(f"{p.name}: OK (console-reachable literals are GBK-encodable)")
    return total


if __name__ == "__main__":
    sys.exit(main())

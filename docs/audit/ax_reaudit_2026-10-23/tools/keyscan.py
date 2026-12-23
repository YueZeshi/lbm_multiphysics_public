"""Scan loader/validator for config-key literals with enclosing function context.

Usage: python keyscan.py <file>
"""
import ast
import sys


def enclosing_intervals(tree):
    funcs = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            funcs.append((n.lineno, n.end_lineno, n.name))
    funcs.sort()
    return funcs


def fn_for(funcs, lineno):
    cand = [f for f in funcs if f[0] <= lineno <= f[1]]
    if cand:
        cand.sort(key=lambda f: f[1] - f[0])
        return cand[0][2]
    return "?"


def main():
    path = sys.argv[1]
    src = open(path, encoding="utf-8").read()
    tree = ast.parse(src)
    funcs = enclosing_intervals(tree)
    rows = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            f = n.func
            if isinstance(f, ast.Attribute) and f.attr in ("get", "pop", "setdefault"):
                how = "." + f.attr
            elif isinstance(f, ast.Name) and f.id in ("_require", "require"):
                how = f.id
            else:
                continue
            key = None
            if n.args and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
                key = n.args[0].value
            if key is not None:
                rows.append((n.lineno, fn_for(funcs, n.lineno), how, key))
        elif isinstance(n, ast.Subscript):
            sl = n.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                rows.append((n.lineno, fn_for(funcs, n.lineno), "[]", sl.value))
    rows.sort()
    for lineno, fn, how, key in rows:
        print(f"{lineno}\t{fn}\t{how}\t{key}")


if __name__ == "__main__":
    main()

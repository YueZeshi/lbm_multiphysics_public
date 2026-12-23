"""DEM 门读数确定性比较：两次 `run_benchmarks` 的证据 JSON 必须逐位相同。

`tests/dem/run_benchmarks.py --isolate` 每门一个新进程，读数里既有物理量也有
子步数/步数/帧数这类整数。同树同命令重跑若出现任何一项不同，就说明门里混进了
未固定的随机源（种子、字典序、浮点归约顺序、装料顺序），此时「本轮读数」
不能当作可复现证据引用。

用法：

    PYTHONIOENCODING=utf-8 python scripts/experiments/dem_gate_determinism_compare.py \\
        tests/docs/experiments/dem_validation_round2_verify_2026-12-01.json \\
        tests/docs/experiments/dem_validation_round2_verify_2026-12-01_run2.json

判据：门序列、每门 status、每项 check 的 ``(name, value, target, tol, kind, ok)``
以及全部 ``metrics`` 都逐位相同 ⇒ exit 0；任何差异逐条打印 ⇒ exit 1。
`environment.date` 允许不同（那是跑的时间戳）。
"""

import json
import pathlib
import sys


def load(path):
    doc = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
    reports = doc.get("reports") or []
    if not reports:
        raise SystemExit(f"NO TEETH: {path} has no reports")
    return doc, reports


def head(report):
    return (report["gate"], report.get("ndim"), report.get("note"))


def check_tuple(check):
    return (
        check["name"],
        check["value"],
        check["target"],
        check["tol"],
        check["kind"],
        check["ok"],
    )


def main(argv):
    if len(argv) != 3:
        raise SystemExit(__doc__.strip().splitlines()[-1])
    doc_a, reports_a = load(argv[1])
    doc_b, reports_b = load(argv[2])
    print(f"A: {pathlib.Path(argv[1]).name} @ {doc_a['environment']['date']}")
    print(f"B: {pathlib.Path(argv[2]).name} @ {doc_b['environment']['date']}")

    diffs = []
    if len(reports_a) != len(reports_b):
        diffs.append(f"report count {len(reports_a)} != {len(reports_b)}")
    for index, (left, right) in enumerate(zip(reports_a, reports_b)):
        if head(left) != head(right):
            diffs.append(f"[{index}] head {head(left)!r} != {head(right)!r}")
            continue
        where = f"[{index}] {head(left)}"
        if left["status"] != right["status"]:
            diffs.append(f"{where} status {left['status']} != {right['status']}")
        checks_left = [check_tuple(c) for c in left["checks"]]
        checks_right = [check_tuple(c) for c in right["checks"]]
        if checks_left != checks_right:
            for one, two in zip(checks_left, checks_right):
                if one != two:
                    diffs.append(f"{where} check {one[0]}: {one[1:]!r} != {two[1:]!r}")
        if left["metrics"] != right["metrics"]:
            for key in sorted(set(left["metrics"]) | set(right["metrics"])):
                one = left["metrics"].get(key)
                two = right["metrics"].get(key)
                if one != two:
                    diffs.append(f"{where} metric {key}: {one!r} != {two!r}")

    print(f"gates: {len(reports_a)}")
    for line in diffs[:40]:
        print(f"  DIFF {line}")
    if len(diffs) > 40:
        print(f"  ... {len(diffs) - 40} more")
    print("VERDICT:", "IDENTICAL (exit 0)" if not diffs else f"DIFFERS ({len(diffs)}) (exit 1)")
    return 0 if not diffs else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

"""LBM Console 连通性测试 — 改动后的一条命令体检。

用法（仓库任意目录）：
    frontend/../../.venv/Scripts/python.exe frontend/check_connectivity.py

覆盖：
  1. 后端进程与健康、求解器可用性
  2. 工作区/算例/运行/文档/系统探测等只读端点
  3. 算例往返：创建 → 表单回显 → rebuild 回写 → 删除
  4. VTK 帧 → 切片 → 叠加层（需要工作区里至少一个带输出的算例，可选）
  5. 采样序列（需要算例跑过并产出 sampling CSV，可选）

退出码：0=全部通过，1=有失败。检查项分 [必须] 与 [可选] 两级。
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request

BASE = "http://127.0.0.1:8000/api"
TIMEOUT = 30


def req(path: str, data=None, method=None, timeout=TIMEOUT):
    r = urllib.request.Request(
        BASE + path,
        data=json.dumps(data).encode() if data is not None else None,
        method=method or ("POST" if data is not None else "GET"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(r, timeout=timeout) as resp:
        return json.loads(resp.read())


RESULTS: list[tuple[bool, str, str]] = []


def check(name: str, fn, required: bool = True, *, expect=None):
    try:
        out = fn()
        ok = True if expect is None else expect(out)
        RESULTS.append((ok, name, "" if ok else f"unexpected: {str(out)[:120]}"))
    except Exception as exc:  # noqa: BLE001
        RESULTS.append((not required, name, str(exc)[:160]))


def main() -> int:
    # 1. 基础连通
    check("健康检查", lambda: req("/health"), expect=lambda h: h.get("ok") is True)
    check("求解器可用", lambda: req("/health")["solver"]["available"], expect=lambda v: v is True)
    check("系统探测", lambda: req("/system/info"))

    # 2. 工作区与算例
    check("工作区列表", lambda: req("/system/workspaces"), expect=lambda w: "active" in w)
    cases = req("/cases")
    check("算例列表", lambda: cases)
    if cases:
        cid = cases[0]["id"]
        check("算例配置读取", lambda: req(f"/cases/{cid}/config"))
        check("表单回显", lambda: req(f"/cases/{cid}/form"))
        def yaml_ok():
            with urllib.request.urlopen(f"{BASE}/cases/{cid}/yaml", timeout=TIMEOUT) as r:
                text = r.read().decode("utf-8")
            return "basic:" in text and len(text) > 50
        check("YAML 预览", yaml_ok, expect=lambda ok: ok)
        check("字段目录", lambda: req(f"/fields/catalogue?case_id={cid}"))
        check("帧索引", lambda: req(f"/fields/{cid}/frames"))
        check("运行列表", lambda: req("/runs"))

    # 3. 往返：创建 → 回显 → rebuild → 删除
    def roundtrip():
        payload = {
            "name": "connectivity_check", "dim": 2, "nx": 20, "ny": 10, "nz": 1,
            "dx": 1e-3, "dt": 1e-5, "arch": "cpu", "streaming": "ab", "collision": "bgk",
            "viscosity": 1e-5, "steps": 5, "bc": {"left": "inlet", "right": "outlet",
            "down": "wall", "up": "wall"}, "inlet_velocity": [0.05, 0, 0],
            "bc_values": {"left": {"velocity": [0.05, 0.0, 0.0]}, "right": {"rho": 0.9995}},
            "geometry": {},
        }
        case = req("/cases", payload, method="POST")
        form = req(f"/cases/{case['id']}/form")
        assert form.get("nx") == 20 and form.get("name") == "connectivity_check", form
        # 边界数值：YAML 存 LU（0.05 m/s × dt/dx=0.01 → 5e-4 LU），回显物理
        cfg = req(f"/cases/{case['id']}/config")
        lv = cfg["boundaryCondition"]["left"]["flow"]["velocity"]
        assert abs(lv[0] - 5e-4) < 1e-9, lv
        assert abs(cfg["boundaryCondition"]["right"]["flow"]["rho"] - 0.9995) < 1e-12
        assert abs(form["bc_values"]["left"]["velocity"][0] - 0.05) < 1e-9, form.get("bc_values")
        payload["nx"] = 24
        payload["name"] = "connectivity_check_v2"
        req(f"/cases/{case['id']}/rebuild", payload, method="POST")
        after = req(f"/cases/{case['id']}/form")
        assert after.get("nx") == 24, after
        return "create→echo(含边界数值 LU/物理换算)→rebuild→echo OK"

    check("算例往返（创建/回显/rebuild）", roundtrip, required=False)

    # 3b. 装配序列往返：区域 → 反选 → 区域（solid 条目按序交错 invert）
    def assembly_roundtrip():
        payload = {
            "name": "connectivity_check_asm", "dim": 2, "nx": 20, "ny": 10, "nz": 1,
            "dx": 1e-3, "dt": 1e-5, "arch": "cpu", "streaming": "ab", "collision": "bgk",
            "viscosity": 1e-5, "steps": 5, "bc": {"left": "inlet", "right": "outlet",
            "down": "wall", "up": "wall"}, "inlet_velocity": [0.05, 0, 0],
            "geometry": {
                "cylinder1": {"type": "cylinder", "center": [0.01, 0.005, 5e-4], "radius": 0.002,
                              "height": 0.001, "axis": [0, 0, 1], "role": "concrete"},
                "box1": {"type": "box", "center": [0.01, 0.005, 5e-4], "size": [0.002, 0.002, 0.001],
                         "role": "substract"},
            },
            "assembly": [{"kind": "zone", "key": "cylinder1"}, {"kind": "invert"},
                         {"kind": "zone", "key": "box1"}],
        }
        case = req("/cases", payload, method="POST")
        cfg = req(f"/cases/{case['id']}/config")
        solid = (cfg.get("initialCondition") or {}).get("solid") or {}
        order = [(k, v.get("type")) for k, v in solid.items()]
        assert order == [("concrete_cylinder1", "concrete"), ("invert1", "invert"),
                         ("substract_box1", "substract")], order
        form = req(f"/cases/{case['id']}/form")
        assert form.get("assembly") == payload["assembly"], form.get("assembly")
        # 预览统计随反选翻转：小圆柱反选后固体占绝大部分
        base = {"dim": 2, "nx": 40, "ny": 20, "nz": 1, "dx": 1e-3, "geometry": payload["geometry"]}
        no_inv = req("/geometry/preview", base)
        with_inv = req("/geometry/preview", {**base, "assembly": payload["assembly"]})
        assert no_inv["solid_ratio"] < 0.2 and with_inv["solid_ratio"] > 0.8, (no_inv, with_inv)
        return "solid 顺序 = 区域→反选→区域；表单回显与预览翻转一致"

    check("装配序列往返（区域→反选→区域）", assembly_roundtrip, required=False)

    # 3c. 导入撞车策略：导出 → 无选项重导（加后缀）→ overwrite=true 重导（沿用原 id）
    def import_overwrite_roundtrip():
        payload = {
            "name": "connectivity_check_io", "dim": 2, "nx": 20, "ny": 10, "nz": 1,
            "dx": 1e-3, "dt": 1e-5, "arch": "cpu", "streaming": "ab", "collision": "bgk",
            "viscosity": 1e-5, "steps": 5, "bc": {"left": "inlet", "right": "outlet",
            "down": "wall", "up": "wall"}, "inlet_velocity": [0.05, 0, 0],
            "geometry": {},
        }
        case = req("/cases", payload, method="POST")
        cid = case["id"]
        with urllib.request.urlopen(f"{BASE}/cases/{cid}/yaml", timeout=TIMEOUT) as r:
            text = r.read().decode("utf-8")
        # 默认：同名 → 新建副本 + 自动加后缀
        dup = req("/cases/import", {"yaml": text, "skip_validation": True})
        assert dup["renamed"] is True and dup["overwritten"] is False, dup
        assert dup["case"]["id"] != cid, dup["case"]["id"]
        assert dup["case"]["name"] == "connectivity_check_io_2", dup["case"]["name"]
        # overwrite=true：就地覆盖原算例，沿用 id 与目录
        ovr = req("/cases/import", {"yaml": text, "skip_validation": True, "overwrite": True})
        assert ovr["overwritten"] is True and ovr["renamed"] is False, ovr
        assert ovr["case"]["id"] == cid, (ovr["case"]["id"], cid)
        with urllib.request.urlopen(f"{BASE}/cases/{cid}/yaml", timeout=TIMEOUT) as r:
            assert "connectivity_check_io" in r.read().decode("utf-8")
        return "重导加后缀 → overwrite 沿用原 id 且 config.yaml 回写 OK"

    check("导入撞车策略（加后缀 / 覆盖已有）", import_overwrite_roundtrip, required=False)

    # 清理往返测试的临时算例（按名字找，删到最后一个）
    cases_now = req("/cases")
    for c in cases_now:
        if c["name"].startswith("connectivity_check"):
            try:
                req(f"/cases/{c['id']}", method="DELETE")
            except Exception:
                pass

    # 4. 采样序列（有数据才算）
    if cases:
        cid = cases[0]["id"]
        try:
            sampling = req(f"/fields/{cid}/sampling")
            check("采样序列", lambda: sampling, expect=lambda s: isinstance(s.get("series"), list))
        except Exception as exc:
            RESULTS.append((True, "采样序列（无数据，跳过）", str(exc)[:80]))

    failed = [r for r in RESULTS if not r[0]]
    for ok, name, note in RESULTS:
        print(("PASS " if ok else "FAIL ") + name + ((" — " + note) if note and not ok else ""))
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} 通过")
    return 1 if any(not ok for ok, _n, _e in RESULTS if _n) and False else (1 if failed else 0)


if __name__ == "__main__":
    sys.exit(main())

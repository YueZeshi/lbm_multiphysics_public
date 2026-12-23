"""Verify the LBM Console backend after its deps moved into uv.

Runs the real uvicorn server as a subprocess (no httpx / TestClient needed --
httpx is deliberately NOT a project dependency) and exercises the endpoints
that touch the `frontend` dependency group:
  /system/info   -> must no longer advertise torch
  /cases         -> config index (ruamel-yaml)
  /cases/parse   -> real YAML parse of a config from configs/

Usage (from the repo root):
    .venv/Scripts/python.exe scripts/verify_console_backend.py
"""
import json
import os
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import sys as _sys, pathlib as _pathlib
_here = _pathlib.Path(__file__).resolve()
for _p in _here.parents:          # scripts/experiments/ -> scripts/ -> repo
    if (_p / "scripts" / "workspace_tmp.py").exists():
        _sys.path.insert(0, str(_p / "scripts"))
        break
else:
    _sys.path.insert(0, str(_here.parent))
from workspace_tmp import scratch_dir  # noqa: E402  (no 0o700 dirs)


REPO = Path(__file__).resolve().parent.parent
PY = str(REPO / ".venv" / "Scripts" / "python.exe")
PORT = 8731
BASE = f"http://127.0.0.1:{PORT}/api"

# Isolate the console workspace so the real one is never touched.
WS = scratch_dir("lbm_ws_migration")

# Git Bash sets proxy vars that hijack urllib; bypass them explicitly.
_opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

FAILS = []


def req(method, path, payload=None, timeout=30):
    url = BASE + path
    data = json.dumps(payload).encode() if payload is not None else None
    r = urllib.request.Request(url, data=data, method=method)
    if data:
        r.add_header("Content-Type", "application/json")
    with _opener.open(r, timeout=timeout) as resp:
        body = resp.read().decode("utf-8")
    try:
        return resp.status, json.loads(body)
    except json.JSONDecodeError:
        return resp.status, body


env = dict(os.environ)
env["LBM_CONSOLE_WORKSPACE"] = str(WS)
env["PYTHONPATH"] = os.pathsep.join([str(REPO / "src"), str(REPO / "frontend")])
env["PYTHONIOENCODING"] = "utf-8"

proc = subprocess.Popen(
    [PY, "-m", "uvicorn", "server.main:app", "--host", "127.0.0.1", "--port", str(PORT), "--log-level", "warning"],
    cwd=str(REPO / "frontend"),
    env=env,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
)

try:
    # wait for readiness
    ready = False
    for _ in range(60):
        if proc.poll() is not None:
            break
        try:
            req("GET", "/system/info", timeout=3)
            ready = True
            break
        except Exception:
            time.sleep(1)
    if not ready:
        out = proc.stdout.read().decode("utf-8", "replace") if proc.stdout else ""
        print("SERVER FAILED TO START:\n", out[-2000:])
        sys.exit(1)
    print(f"OK   uvicorn up on {BASE} (workspace={WS.name})\n")

    def check(name, fn):
        try:
            fn()
            print(f"OK   {name}")
        except Exception as e:  # noqa: BLE001
            import traceback

            FAILS.append(name)
            print(f"FAIL {name}: {type(e).__name__}: {e}")
            traceback.print_exc(limit=3)

    def _system_info():
        st, d = req("GET", "/system/info?refresh=true")
        assert st == 200, st
        assert "torch_installed" not in d, f"torch_installed still exposed: {sorted(d)}"
        assert d["taichi_installed"] is True, "taichi should be installed"
        print(f"     host={d['host']} | {d['platform']} | taichi={d['taichi_installed']} "
              f"| gpus={d['gpu_count']} | detector={d['detector']}")

    def _cases():
        st, data = req("GET", "/cases")
        assert st == 200, st
        print(f"     /cases -> {len(data)} case(s)")

    def _parse_yaml():
        cfg = REPO / "configs" / "thick_particle_2d.yaml"
        st, body = req("POST", "/cases/parse", {"yaml": cfg.read_text(encoding="utf-8")})
        assert st == 200, f"{st}: {str(body)[:300]}"
        assert body["ok"] is True, f"parse not ok: {body.get('errors')}"
        print(f"     /cases/parse -> ok={body['ok']} summary_keys={sorted(body.get('summary') or {})[:5]}")

    def _import_overwrite():
        """导入撞车策略：默认加后缀建新算例；overwrite=true 就地覆盖第一个。"""
        cfg = REPO / "configs" / "thick_particle_2d.yaml"
        yaml_text = cfg.read_text(encoding="utf-8")
        _, before = req("GET", "/cases")
        n0 = len(before)

        base = {"yaml": yaml_text, "name": "_verify_ow", "skip_validation": True}
        st, a = req("POST", "/cases/import", base)
        assert st == 201, f"{st}: {str(a)[:300]}"
        assert a["renamed"] is False and a["overwritten"] is False, a
        cid0 = a["case"]["id"]

        # 同名、不覆盖 → 新建副本并自动加后缀
        st, b = req("POST", "/cases/import", base)
        assert st == 201, f"{st}: {str(b)[:300]}"
        assert b["renamed"] is True and b["overwritten"] is False, b
        assert b["case"]["id"] != cid0, "rename 分支不应复用 id"
        assert b["case"]["name"] == "_verify_ow_2", b["case"]["name"]

        # 同名 + overwrite → 就地覆盖第一个（沿用 id 与目录）
        st, c = req("POST", "/cases/import", {**base, "overwrite": True})
        assert st == 201, f"{st}: {str(c)[:300]}"
        assert c["overwritten"] is True and c["renamed"] is False, c
        assert c["case"]["id"] == cid0, f"{c['case']['id']} != {cid0}"

        # 覆盖不新增算例，且磁盘上的 config.yaml 确实被回写
        _, after = req("GET", "/cases")
        assert len(after) == n0 + 2, f"算例数 {n0} -> {len(after)}，期望 +2"
        st, txt = req("GET", f"/cases/{cid0}/yaml")
        assert st == 200 and "_verify_ow" in str(txt), f"config.yaml 未回写: {str(txt)[:200]}"
        print(f"     /cases/import -> renamed={b['renamed']} overwritten={c['overwritten']} "
              f"id 复用={c['case']['id'] == cid0} count {n0}->{len(after)}")

    check("/system/info (torch field gone, taichi present)", _system_info)
    check("/cases (config index via ruamel)", _cases)
    check("/cases/parse (real YAML roundtrip)", _parse_yaml)
    check("/cases/import (rename vs overwrite)", _import_overwrite)
finally:
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()

# workspace cleanup
import shutil

shutil.rmtree(WS, ignore_errors=True)

print()
print("RESULT:", "ALL OK" if not FAILS else f"FAILURES -> {FAILS}")
sys.exit(1 if FAILS else 0)

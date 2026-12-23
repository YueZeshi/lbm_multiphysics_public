"""prewarm_jit.py — 显式管理求解器编译变体:把生产算例的 kernel 集合预热进
Taichi 离线缓存。

背景(实测,cache_probe):
- 同区域/分辨率 + 同编译期 flag 组合 → 离线缓存 100% 命中,重跑启动 ~14s
  (缓存查找本身毫秒级;14s 是 config 解析 + 字段分配 + 导入的下限)。
- 冷 JIT(~1-3 min)只发生在**新编译变体**:UDF flag 开关 / streaming /
  collision / 物种数 / 分区数 / BC 类型 / arch 任一不同即为新变体。
- Taichi 1.7.4 的 Python AOT 只有导出(save 给 C++ 运行时),没有 Python 端
  load+launch——AOT 无法加速本项目自身的执行路径;预热离线缓存是等价的
  显式管理形态。

用法:
  python scripts/prewarm_jit.py --registry scripts/jit_variants.yaml
  python scripts/prewarm_jit.py --registry scripts/jit_variants.yaml --only thin-base,thin-poro
  python scripts/prewarm_jit.py configs/foo.yaml configs/bar.yaml --arch cuda

对每个变体:深拷贝配置 → 输出隔离(不产生采样/VTK)→ run_case(steps=2)
→ 汇报墙钟与缓存文件增量(增量 0 = 全命中)。
"""

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ruamel.yaml import YAML  # noqa: E402


def _cache_dir():
    """Taichi 离线缓存目录(环境变量优先,否则 taichi 默认)。"""
    import os

    env = os.environ.get("TI_OFFLINE_CACHE_FILE_PATH")
    if env:
        return Path(env)
    import taichi as ti

    ti.init(arch=ti.cpu)
    return Path(ti.cfg.offline_cache_file_path)


def _count_files(d: Path) -> int:
    return sum(1 for _ in d.rglob("*") if _.is_file())


def _isolate(cfg: dict, name: str) -> dict:
    """输出隔离:预热不产生采样/VTK/快照。"""
    cfg = copy.deepcopy(cfg)
    cfg["basic"]["name"] = f"prewarm_{name}"
    out = cfg.setdefault("outputControl", {})
    if "vtk" in out:
        out["vtk"]["interval"] = 10**9
    if "snapshot" in out:
        out["snapshot"]["interval"] = 10**9
    cfg.pop("sampling", None)
    return cfg


def _load_registry(path: Path, only=None):
    yaml = YAML(typ="safe")
    reg = yaml.load(open(path, encoding="utf-8")) or {}
    variants = []
    for item in reg.get("variants", []):
        if only and item["name"] not in only:
            continue
        variants.append(item)
    return variants


def prewarm_one(name: str, config: str, arch: str | None, cache: Path) -> int:
    from ruamel.yaml import YAML

    from LBM.app import run_case

    yaml = YAML(typ="rt")
    cfg = yaml.load(open(config, encoding="utf-8"))
    if arch:
        cfg["basic"]["arch"] = arch
    before = _count_files(cache)
    t0 = time.perf_counter()
    try:
        run_case(_isolate(cfg, name), steps=2)
        rc = 0
    except Exception as e:  # noqa: BLE001 — 预热失败要继续跑其余变体
        print(f"  ❌ FAILED: {e}")
        rc = 1
    wall = time.perf_counter() - t0
    new = _count_files(cache) - before
    tag = "HIT" if (new == 0 and rc == 0) else ("NEW-VARIANT" if rc == 0 else "FAIL")
    print(f"  {tag}: {wall:6.1f}s, cache +{new} files")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("configs", nargs="*", help="直接指定 config yaml(跳过注册表)")
    ap.add_argument("--registry", default=str(Path(__file__).parent / "jit_variants.yaml"))
    ap.add_argument("--only", help="逗号分隔的变体名过滤(仅 --registry 时生效)")
    ap.add_argument("--arch", help="覆盖每个变体的 basic.arch")
    args = ap.parse_args()

    cache = _cache_dir()
    print(f"offline cache: {cache} ({_count_files(cache)} files)")
    only = set(args.only.split(",")) if args.only else None

    if args.configs:
        jobs = [(Path(c).stem, c, args.arch) for c in args.configs]
    else:
        jobs = [
            (v["name"], v["config"], args.arch or v.get("arch"))
            for v in _load_registry(Path(args.registry), only)
        ]
    if not jobs:
        print("nothing to prewarm")
        return 1

    fails = 0
    print(f"prewarming {len(jobs)} variant(s):")
    for name, config, arch in jobs:
        print(f"— {name} [{arch or 'cfg'}] ({config})")
        fails += prewarm_one(name, config, arch, cache)

    print(f"done: {len(jobs) - fails}/{len(jobs)} ok, cache now {_count_files(cache)} files")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())

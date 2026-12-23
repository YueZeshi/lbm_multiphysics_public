#!/usr/bin/env bash
# LBM 本地 CI — 语法/风格/单元/流场/物理验证
#
# 用法:
#   .github/scripts/run_ci.sh            # 全量
#   .github/scripts/run_ci.sh --fast     # 快速 (跳过流场测试与物理验证)
#
# 依赖: Python 3.12 venv (.venv_wsl), uv, Taichi CPU backend

set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

echo "=== LBM CI ($(git log --oneline -1 2>/dev/null || echo 'no commits')) ==="

make lint
make test-unit

if [[ "${1:-}" != "--fast" ]]; then
    make test-flow
    echo "=== Physics validation (timeout 300s) ==="
    timeout 300 make validate
fi

echo "=== CI PASSED ==="

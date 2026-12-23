.PHONY: test test-fast test-all test-all-serial test-slow test-sweep test-affected \
	test-dir test-profile test-console validate preflight lint ci clean setup hooks \
	doc-links annotations check-complexity typecheck

# ═══════════════════════════════════════════════════════════════════
# LBM 项目 — 统一命令入口
# ═══════════════════════════════════════════════════════════════════

# ── Python 解析（按 venv 布局探测，不按 $(OS) 分支）────────────
# 探测顺序：.venv/Scripts/python.exe (Windows) → .venv/bin/python (Unix)
#         → .venv_wsl/bin/python (CI 的 UV_PROJECT_ENVIRONMENT) → 系统解释器。
#
# 为什么不能按 $(OS) 分支：Git Bash 会导出 OS=Windows_NT，但用的是 POSIX 路径，
# 于是 `ifeq ($(OS),Windows_NT)` 成立却查不到 .venv/bin/python，最终**静默落到
# 系统 python3**（缺项目依赖，表现为 `No module named ruff` 之类的怪错）。
# 按文件存在性探测对两种 shell 都正确。
VENV := .venv
PYTHON := $(firstword $(wildcard $(VENV)/Scripts/python.exe) \
                     $(wildcard $(VENV)/bin/python) \
                     $(wildcard .venv_wsl/bin/python) \
                     python3)
# 缺 venv 时明确告警，而不是让后续目标带着系统解释器跑出一堆误导性错误。
ifeq ($(PYTHON),python3)
$(warning ⚠️  未找到 .venv（已探测 .venv/Scripts、.venv/bin、.venv_wsl/bin）。)
$(warning ⚠️  将使用系统 python3，很可能缺少项目依赖 —— 请先运行 `make setup`。)
endif
PYTEST = $(PYTHON) -m pytest

# ── 快速测试 (跳过 slow) ─────────────────────────────────────────
# 默认道 = `--lane fast`（= `-m "not slow"`，与 pyproject addopts 同一口径）；
# 3D 只在默认道保证「不 NaN」，3D/慢道见 pyproject.toml 的 markers 注释。
# 道名与表达式只有一处定义：scripts/pytest_lanes.py，别手写 -m（恒真式会拖进 ladder）。
# 默认道也走串行 runner：裸 pytest 单进程在 tests/amr 上会触发 Taichi 多 solver
# 的 access violation（R60/R94）。runner 会把「不碰 Taichi/求解器」的门按
# --batch-size 合并进同一进程，pytest node id 不变，失败仍按模块单独归因重放。
JOBS ?= 1
BATCH ?= 8
test-fast:
	$(PYTHON) scripts/run_tests_serialized.py --lane fast -j $(JOBS) --batch-size $(BATCH)

test: test-fast

# ── 慢速测试 (显式运行) ──────────────────────────────────────────
# 走串行 runner：本仓库 53 % 的测试是 slow（ax 守恒/精度/量纲门几乎全在里面的
# JIT 集成测试），裸 pytest 单进程跑这一整批会在中途被 Taichi DLL 打死。
#
# 时间都花在「每模块一个子进程 + 该模块的 Taichi JIT」上，所以剪测试数量的收益
# 远小于两条结构性杠杆：JOBS>1（模块并行、仍是一模块一进程 ⇒ 隔离性质不变），
# 以及把多点阶梯/收敛阶/全格扫描挪进 sweep 道（make test-sweep 仍跑得到）。
# 读数 = 跑一次 `make test-slow` 的汇总行（PASS/SKIP/FAIL 计数，不写死：G1/R72）。
# JOBS=1 是缺省：WSL 4GB 上限下保持串行，16GB 原生机上 JOBS=4 约等比缩墙钟。
# JOBS=auto（推荐在混合负载的机器上用）：按 CPU 核数、可用内存与热守卫
# （R92）自动定并行度并打印每条约束的读数；auto 模式下只并行**静态批次**，
# Taichi/求解器批次始终串行（R07）。
test-slow:
	$(PYTHON) scripts/run_tests_serialized.py --lane daily -j $(JOBS)

# 阶梯/收敛阶/全格扫描：改动其覆盖的算子时才需要跑（或夜间全量）。
test-sweep:
	$(PYTHON) scripts/run_tests_serialized.py --lane sweep -j $(JOBS)

# ── 按改动选测 (make test-affected [REF=HEAD~3|STAGED=1] [TIER=daily|fast|sweep|all|every]) ──
# 分层不只是把贵的挪走，还要让「改了 ax 化学」不必等 3D 的 JIT：
# scripts/select_tests.py 把源码路径映射到测试道（见该文件表格 +
# tests/misc/test_select_tests_map.py 的门），认不出来的路径 **升级成全量并点名**，
# 纯文档改动返回 77 = 「没得跑」而不是「跑挂了」。
TIER ?= daily
test-affected:
	@$(PYTHON) scripts/select_tests.py --tier $(TIER) \
		$(if $(REF),--ref $(REF),$(if $(STAGED),--staged)) --run; \
	ret=$$?; \
	if [ $$ret -eq 77 ]; then echo "test-affected: docs/scratch only, nothing to run"; exit 0; fi; \
	exit $$ret

# ── 全量测试 ─────────────────────────────────────────────────────
# 全量默认走串行 runner：裸 pytest 单进程跑全量会被 Taichi DLL 的偶发
# SIGSEGV 整体击杀（2026-09-13 Windows 原生机实测），且 JIT 高水位在进程内
# 不归还——串行 runner 每模块一个子进程，崩溃隔离 + 峰值内存有界。
#
# 必须显式换道：pyproject 的 addopts 带 `-m 'not slow'`，不换道时本目标
# 名为「全量」实为快速道——整个 slow 道（含 test_ax_physical_units_scalar 这条
# 面半径量纲门与标量闭合的记账/守恒门）会被静默剔除。用 `--lane every` 而不是
# 手写 `-m "slow or not slow"`：那条恒真式把 sweep 阶梯也算进全量（用户裁定）。
# 只要 fast+daily、不要 sweep 时用 `--lane all`。slow 读数 = `make test-slow` 汇总行。
test-all:
	$(PYTHON) scripts/run_tests_serialized.py --lane every -j $(JOBS)

# ── 全量测试（内存有界，防闪退）────────────────────────────────
# 每个测试模块单独子进程串行执行：Taichi JIT/内核缓存随进程退出整体释放，
# 峰值 RSS 受限于单个最大模块，适合低内存设备（见 AGENTS.md 内存预算）。
test-all-serial: test-all

# ── 单目录/单文件与成本画像 ────────────────────────────────────────
# 单跑某子集用 test-dir（道次仍由 pytest_lanes 管，默认走 addopts 的 fast）；
# 想跑「改动会碰到的道」用 test-affected。test-profile 出逐模块秒表。
test-dir:
	$(PYTHON) scripts/run_tests_serialized.py $(DIR) $(FILE) -j $(JOBS) --top $(or $(TOP),20)

test-profile:
	$(PYTHON) scripts/run_tests_serialized.py $(DIR) --lane $(or $(LANE),fast) \
		-j $(JOBS) --top $(or $(TOP),20) --profile-out $(or $(PROFILE_OUT),tmp/profile.json)

# ── 按类别 (tests/ 已按 core/flow/scalar/misc 分层) ─────────────
test-unit:
	$(PYTEST) tests/core/ -q --tb=short

test-flow:
	$(PYTEST) tests/flow/test_lbm2d.py tests/flow/test_lbm2d_evolution.py \
		tests/flow/test_lbm2d_poiseuille.py tests/flow/test_lbm2d_init.py -q --tb=short

test-slbm:
	$(PYTEST) tests/flow/test_lbm2d_slbm.py tests/flow/test_slbm3d.py -q --tb=short

test-chemistry:
	$(PYTEST) tests/scalar/test_lbm2d_chemistry.py tests/scalar/test_mrt_chemistry_regression.py \
		tests/flow/test_mrt_full.py -q --tb=short

test-thermal:
	$(PYTEST) tests/scalar/test_lbm2d_thermal.py -q --tb=short

test-e2e:
	$(PYTEST) tests/misc/test_end_to_end.py tests/misc/test_check_config_validation.py \
		tests/misc/test_cantera_tool.py -q --tb=short

# ── 前端控制台 API 测试 (frontend/server/tests/) ─────────────────
# 纯 pytest（FastAPI TestClient + httpx），不触碰 Taichi JIT；「全量 + 测试基建」
# 改造（2026-10-23）新增：校验 bridge 配置往返回显、ax 新口径、p_abs 台账导出等。
# 依赖 frontend 依赖组（pyproject [dependency-groups] frontend，含 httpx）。
# 注意：必须显式跑 frontend/server/tests/，pyproject 的 addopts 不会自动覆盖它。
test-console:
	$(PYTEST) frontend/server/tests/ -q --tb=short --no-header

# ── 物理验证 ─────────────────────────────────────────────────────
validate:
	$(PYTHON) scripts/validate_physics.py

# ── 内存/闪退 预防性检测 (起跑前评估卡退风险) ──────────────────
# exit: 0=安全, 1=警告, 2=阻塞。用法: make preflight CASE=examples/3D/pyrolysis_validation/config.yaml
# 或 make preflight ARGS="--nx 100 --ny 40 --nz 40 --dim 3"
preflight:
	$(PYTHON) scripts/preflight.py $(if $(CASE),--config $(CASE),$(ARGS))

# ── 预编译 Taichi kernel 到离线缓存 (首次 JIT 预热) ─────────────
precache:
	$(PYTHON) scripts/precache.py

# ── CI 全量检查 (提交前运行) ─────────────────────────────────────
ci: test-unit test-flow test-e2e validate

# ── 复杂度门禁 (R7: 禁止新增 CC>=30 的函数, 见 scripts/ci/) ─────
check-complexity:
	$(PYTHON) scripts/ci/check_complexity.py

# ── 类型检查门禁 (R7: mypy 门禁范围 config/run/util/GEO; R10: +协议定义) ─
typecheck:
	$(PYTHON) -m mypy src/LBM/config src/LBM/run src/LBM/util src/LBM/GEO src/LBM/common/_protocols.py

# ── 语法/风格/文档路径 ───────────────────────────────────────────
# NOTE: use `$(PYTHON) -m ruff`, never `uv run ruff`. `uv run` re-syncs .venv
# against pyproject; if a solver process is holding a DLL, that sync aborts
# half-way and leaves the venv broken (frontend/DEVELOPMENT.md #12).
#
# `make lint` = 语法 + doc-links + ruff（R73：反引号里的仓内路径必须存在）。
# doc-links 放在 ruff 之前：ruff 目前有存量违规（HEAD 基线即红），放后面会让路径门永远跑不到。
# 快道保持快：no_future_annotations 单独走 `make annotations`（hook/CI 用）。
lint:
	$(PYTHON) scripts/check_syntax.py
	$(PYTHON) scripts/check_doc_links.py
	$(PYTHON) -m ruff check src/ tests/ --quiet

# ── 文档路径门（R73）────────────────────────────────────────────
# 扫 AGENTS.md / README.md / PROJECT.md / DESIGN.md / AGENTS.zh.md + docs/**/*.md
# 里反引号标注的仓内路径；0 文件或 0 token 会以 NO TEETH 退出 2。
doc-links:
	$(PYTHON) scripts/check_doc_links.py

# ── R17 门：禁止 from __future__ import annotations ─────────────
# 扫 src/tests/scripts；只有同时含 ti 装饰器的文件才算违规，纯 Python 模块放行。
# 存量违规登记在 scripts/no_future_annotations_baseline.txt（EXEMPT），新命中即红；
# 清理后用 --update-baseline 刷新。不进 lint（保持快）；hook 与 CI static job 调用。
annotations:
	$(PYTHON) scripts/no_future_annotations.py

# ── Git hooks ───────────────────────────────────────────────────
# 安装后每次 commit 走 .githooks/pre-commit（语法 + 注解 + ruff + 快道测试）。
hooks:
	git config core.hooksPath .githooks
	@echo "已安装 .githooks/pre-commit；用 git commit --no-verify 跳过"

# ── 清理 ─────────────────────────────────────────────────────────
clean:
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -type d -name '.pytest_cache' -exec rm -rf {} + 2>/dev/null || true
	rm -rf .mypy_cache .ruff_cache

# ── 环境设置 ─────────────────────────────────────────────────────
# Single command, single source of truth. `uv sync` installs every dependency
# group (solver + frontend console + dev tooling) into .venv, resolved and
# pinned by uv.lock. Do NOT use `pip install -e .`: it bypasses the lockfile and
# creates packages invisible to uv, which the next `uv sync` then deletes.
#
# The verify step deliberately does NOT use $(PYTHON): that variable is expanded
# when the Makefile is *parsed*, i.e. before `uv sync` has created .venv — on a
# fresh clone it would still point at the system python3 and the check would
# fail spuriously. `uv run --no-sync` resolves the project interpreter without
# re-syncing (so it cannot abort a sync half-way; frontend/DEVELOPMENT.md #12).
setup:
	uv sync
	uv run --no-sync python scripts/verify_dependency_env.py

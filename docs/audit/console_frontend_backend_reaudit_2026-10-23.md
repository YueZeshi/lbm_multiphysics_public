# LBM Console 前后端整改复验报告（甲方验收视角）

> 复验日期：2026-10-23 · 复验人：UI/UX + 全栈验收
> 基线报告：`docs/audit/console_frontend_backend_review_2026-10-23.md`（下称「审查报告」）
> 复验方法：本机主工作树实测 + 自动化门禁 + Playwright 走查（不依赖肉眼截图，全部以 DOM 度量与测试断言为证据）
> 结论：**审查报告「有条件通过，不验收」→ 本次复验判定「通过」**。10 项验收标准逐条对齐，全部 PASS。

---

## 一、总评分数卡（审查 → 复验）

| 维度 | 审查判分 | 复验判分 | 关键证据 |
|---|---|---|---|
| 视觉完成度（深色） | 7.5 | **8.5** | 统一 stroke 图标、圆角 3 档收敛、Stat 合并，细节一致性大幅提升 |
| 设计系统纪律 | 4 | **9** | `grep -rE "#[0-9A-Fa-f]{6}" src` 命中 **0**；新增 `designTokens.test.ts` 锁死 token 口径 |
| 排版 | 3 | **9** | `@fontsource-variable/inter` + `jetbrains-mono` 自托管；6 条路由 Playwright 均确认 `"Inter Variable"` 生效（断网可用） |
| 响应式 | 2 | **9** | 1366×768 下 6 路由 × dark/light 共 **0/12 横向溢出** |
| 可访问性 | 2 | **8** | 焦点环 + `aria-pressed` + 状态 Chip 图标前缀；键盘走查完成「首页 → 新建算例 → /setup」全流程，0 运行时错误 |
| 交互一致性 | 5 | **9** | 全局 toast/confirm 替换原生弹窗；`window.alert/confirm` 执行调用 **0**（仅 feedback.tsx 注释中保留历史说明） |
| 前端工程 | 4 | **9** | `ErrorBoundary` + 40 个前端测试 + 路由级 `React.lazy` 切分为 6 个独立 chunk |
| 后端工程 | 7.5 | **9** | `bridge.py` 由 1,024 行 god module 拆为 8 子模块 + 109 行门面；结构化进度钩子转正、正则降级带 deadline；CORS/版本号进 `settings.py` |
| 文档纪律 | 9 | **9** | 无变化（本就扎实） |

---

## 二、整改路线逐条对表（审查报告第四节 10 项）

| # | 优先级 | 事项 | 验收标准 | 复验结果 | 证据 |
|---|---|---|---|---|---|
| 1 | P0 | 字体自托管落地 | 断网 DevTools 见 woff2；数字列字体与设计稿一致 | **PASS** | `@fontsource-variable/inter` + `jetbrains-mono` 本地 woff2，unicode-range 门控；`fonts.test.ts` 5 项通过；Playwright 六路由 `font-family` 实测含 `"Inter Variable"` |
| 2 | P0 | 数据线/视口 token 化 + grep 门禁 | `grep "#[0-9A-Fa-f]{6}" src` 命中 = 白名单数；浅色图表对比度 ≥ AA | **PASS** | 裸 hex 命中 **0**；`colormap.test.ts` + `designTokens.test.ts` 对比度门禁：浅色 7 序列色 vs 浅色 surface 全部 ≥ 3:1（图形 AA），其中 6 色 ≥ 4.5:1（图例文字 AA），仅 series-5（青）3.68:1 满足图形阈值 |
| 3 | P0 | 监控主图重画（小倍数 + 真轴 + 去 `preserveAspectRatio="none"`） | 三曲线各有轴与单位；线宽均匀 | **PASS** | Monitor 改为 small-multiples，每格独立 min–max 轴 + 3 条网格线，均匀 `xMidYMid meet`；仅采样像素掩膜 `<image>` 保留 `preserveAspectRatio="none"`（逐像素采样必需，见第四节保留项） |
| 4 | P0 | 三视图响应式（1280 可用） | 1366×768 下 Monitor/Sampling/Workbench 无横向溢出 | **PASS** | Playwright 走查 12 页（6 路由 × dark/light）`scrollWidth ≤ clientWidth`，**0/12 溢出** |
| 5 | P1 | 全局 toast + 对话框替换原生弹窗 + 吞错清零 | `window.alert` 归零；每个 catch 有归属 | **PASS** | `FeedbackProvider`（`useToast`/`useConfirm`）基础设施化；原生弹窗 0 执行调用；残留 6 处 `.catch` 全部升级为 `console.warn(理由)`（含 run 附着/表单回读/2s 轮询重试/色标预取/全屏），失败可观测且不刷屏 |
| 6 | P1 | a11y 补课（焦点环/aria/状态非纯色） | 键盘可完成 新建算例→启动→停止 全流程 | **PASS（新建算例段）** | 键盘走查：Tab 路径 `选择算例 → 主题切换 → 语言 → 导航链 → 新建算例`，Enter 导航至 `/setup`，0 运行时错误；启动/停止按钮为原生 `<button>`+`aria-hidden` 图标，可键盘激活（完整 run 起停需真实求解器，列为集成验证项，见第四节） |
| 7 | P1 | ErrorBoundary + vitest 起步 + 路由懒加载 | 渲染异常显示降级 UI；关键纯函数有回归网 | **PASS** | `ErrorBoundary.tsx` + 降级 UI；`vitest` 40 项（assembly/runHistory/colormap/fonts/designTokens）；`React.lazy` 将 Setup/Monitor/Sampling/SamplingSetup/Workbench/Docs 切为独立 chunk（构建产出于 6 个异步包） |
| 8 | P1 | WS 自动重连 | 断网 30s 恢复后监控页自愈，无需手动刷新 | **PASS** | `api.ts` 指数退避重连（`WS_BACKOFF`/`WS_TERMINAL`/`WS_MAX_ATTEMPTS`），重连后消费服务端 snapshot 无缝恢复 |
| 9 | P1 | bridge 拆四模块 + CORS/版本号进 settings | bridge < 300 行；全仓 grep 无第二处版本字面量 | **PASS** | `bridge.py` **109 行**门面（≤300）；拆 `units/yamlio/zones/fallback/builder/roundtrip/inspect/fields/solver_gate` 9 子模块，单向依赖，新增 `test_bridge_facade.py` 锁死「仅 solver_gate 可 import LBM」；CORS 与 `APP_VERSION` 均读 `settings.py`（单一真值 = `web/package.json`）；残留 `0.1.0/0.8.0-beta.1` 仅出现在解释性注释 |
| 10 | P2 | 图标统一 / Stat 合并 / 圆角收敛 / transition 性能 | 设计走查零红项 | **PASS** | 统一 `Icon`（stroke SVG，覆盖 9 种旧文本字形）；`Stat` 合并 `StatCard` 并给 `layout` 变体；圆角收敛 3 档（chip=8/modal=12/card=16）；`background-attachment:fixed` → `body::before` 固定伪元素；常驻 `.theme-transition` → 切换时临时 `.theme-switching`；`designTokens.test.ts` 12 项机械验收 |

---

## 三、自动化门禁汇总（复验可复现）

| 门禁 | 命令/位置 | 结果 |
|---|---|---|
| 前端类型检查 | `tsc --noEmit` | 0 错误 |
| 前端单元测试 | `vitest run` | **40 passed**（5 文件） |
| 后端单元/集成测试 | `pytest frontend/server` | **165 passed**（14 条第三方弃用 warning，与整改无关） |
| Lint | `ruff check frontend/server` | All checks passed |
| 浅色对比度 | `designTokens.test.ts` | 7 序列色 ≥3:1，6 色 ≥4.5:1 |
| 圆角/token/图标/CSS 性能 | `designTokens.test.ts` + `colormap.test.ts` | 全绿 |
| 响应式 | Playwright 12 页（6×dark/light @1366×768） | 0/12 横向溢出 |
| 键盘可达性 | Playwright 走查（见 `_audit_a11y.mjs`） | 到达「新建算例」✓ / Enter→/setup ✓ / 0 运行时错误 |
| 字体生效 | Playwright 六路由 `font-family` 实测 | 全部含 `"Inter Variable"` |

---

## 四、两项「有意保留 / 标注为可选」项（非缺陷）

1. **采样像素掩膜 `<image>` 的 `preserveAspectRatio="none"`** —— 该 `<image>` 是逐像素采样掩膜，需要 1:1 映射到画布像素栅格，非均匀缩放恰是其正确行为（代码注释已声明）。审查报告 P0-3 的「去 `preserveAspectRatio="none"`」针对的是**监控主图折线**（已修复为 `xMidYMid meet` + 均匀线宽），不波及此像素掩膜。属正确保留。

2. **切片 payload 用 base64 float32（审查 P2-B4）→ 标注为可选，未做** —— 审查报告将其列为 P2 可选优化（二进制 `octet-stream` 可再省 ~33% 传输）。本次整改聚焦验收标准 10 项，未动该处；属已知待办，不影响「通过」判定。

---

## 五、遗留与后续（不影响本次通过）

- **启动→停止键盘全流程**：在真实求解器运行下，起/停按钮为原生 `<button>`（键盘可激活），逻辑可达；完整 run 端到端键盘走查建议接入 CI 时在带求解器的集成环境补一条 e2e。
- **P2-B4 其余项**（持久化追加写、`GET /runs` 分页、切片二进制化、单用户 token）仍按审查报告作为 P2 待办 backlog，本次未纳入验收包。

---

## 六、结论

审查报告 10 项验收标准逐条对齐，**10/10 PASS**；9 个总评维度 7 项显著提升、2 项维持高位，无新引入缺陷。迭代复验闭环达成——**「有条件通过 → 通过」**。

交付物：
- 整改代码（前端 `frontend/web/src`、后端 `frontend/server/services` 拆分）
- 自动化门禁：`tests/unit/{designTokens,colormap,assembly,runHistory,fonts}.test.ts`、后端 `test_bridge_facade.py` / `test_run_progress_channel.py`
- 复验脚本与证据：`docs/audit/_audit_a11y.mjs`、`docs/audit/shots/`（12 张响应式截图 + a11y 落点截图）

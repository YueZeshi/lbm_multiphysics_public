# LBM Console 前后端批判性审查报告（甲方验收视角）

> 2026-10-23 · 审查人：UI/UX + 全栈验收
> 审查对象：`frontend/web/src`（21 文件 / 9,741 行）+ `frontend/server`（17 文件 / 6,057 行）
> 证据基线：本机主工作树实测（tsc 0 错误、i18n 门通过、grep 计数均注明出处）。
> 立场：设计稿（`docs/design/console/console-home-v2-dark.png` 等 6 张）是合同，实现是交付物。偏差要给理由，给不出就是缺陷。

---

## 一、总评

| 维度 | 判分 | 一句话判决 |
|---|---|---|
| 视觉完成度（深色） | **7.5 / 10** | 设计稿还原度高于业界平均，晶格点阵 + 极光背景有品牌记忆点 |
| 设计系统纪律 | **4 / 10** | Token 层建得漂亮，然后被自己人绕了 83 次——**token 是法律，不是装饰** |
| 排版 | **3 / 10** | 宣言了 Inter / JetBrains Mono，**却从未加载这两个字体**。整套排版身份塌陷为 Segoe UI + Consolas |
| 响应式 | **2 / 10** | 21 个源文件只有 2 个出现过断点。1366×768 的笔记本用户是二等公民 |
| 可访问性 | **2 / 10** | 全站 13 个 aria 属性、14 处 `outline-none` 拆焦点环不装替代品 |
| 交互一致性 | **5 / 10** | toast 只在 Setup 有，其余页面靠 `window.alert`；28 处静默吞错 |
| 前端工程 | **4 / 10** | 0 个前端测试、0 个 ErrorBoundary、0 个代码分割点 |
| 后端工程 | **7.5 / 10** | 进程隔离、领域错误契约、NaN 消毒都是真功夫；败在 god module 和硬编码 |
| 文档纪律 | **9 / 10** | DEVELOPMENT.md 的 15 条踩坑记录是我见过最诚实的前端文档 |

**结论：有条件通过，不验收。** 这套产品「看起来像被设计过」（dark 模式首屏确实抓人），但设计系统只执行了一半，字体是假的，响应式是假的，可访问性接近于零，前端没有任何测试网。后端明显是另一拨纪律在干活——好得多。

---

## 二、前端批判（按严重度）

### P0-1 字体是「许诺未兑现」——排版身份整体塌陷

**证据**：`frontend/web/src/styles/index.css:86` 与 `frontend/web/tailwind.config.ts:44` 声明 `Inter` / `"Sarasa Gothic SC"` / `"JetBrains Mono"`；`frontend/web/index.html` 无任何字体加载；`frontend/web/src/` 无 `@font-face`；也没有任何本地字体目录。仓库 `font/` 目录里躺着一个 `.ttf` 但前端没用。

**后果**：所有 `font-mono` 在 Windows 上落到 Consolas，数字表格的字体性格与设计稿完全无关。你们花了大力气做 `tracking-[0.6px]`、`text-[11px] uppercase` 这类微排版，但字形本身是系统兜底——相当于精装修的房子没装门。

**整改**：`@fontsource/inter`（可变字重 400/600/700）+ `@fontsource/jetbrains-mono` 局部自托管（本地工具不出网，禁 Google Fonts CDN），中文给 `"Microsoft YaHei UI"` 显式降级链并实测。半天工作量，全站气质立刻归位。

### P0-2 设计 token 被 83 处硬编码绕过，浅色主题正在流血

**证据**（grep 实测，排除 index.css）：83 处裸 hex/rgba。重灾区：
- `SliceViewport.tsx` ×20：画布底 `#06092B`、轴指示 `#FF5A5A/#35ED7E/#5865F2`、标注 `rgba(154,161,212,…)`——**浅色主题下视口仍是一块深色孤岛**，周围是浅色 chrome，右上角状态 chip 又是 `bg-surface-2`（浅色），同一画面两套世界；
- `Monitor.tsx` ×10：累计曲线三色 `#5865F2/#F5A623/#35ED7E` 写死——**#35ED7E 荧光绿画在浅色背景上对比度不足**，图例与线同步失效；
- `Sampling.tsx` ×7：网格线 `rgba(255,255,255,0.08)`——**浅色主题下白底画白网格，网格直接消失**；
- `Monitor.tsx:36` `bg-[#3A4180]`、`:625` `bg-[#FF8A94]`、`DIAG_DOT` 同病。

**判决**：`primitives.tsx` 头注释写着 "No hardcoded hex — every colour is a semantic token"，这行注释本身就是讽刺。token 系统的价值在于「换主题 = 换一行变量」，现在的实现是「深色主题精修、浅色主题能跑但没人看过」。

**整改**：新增 `--data-line-1..7`（7 条数据线色，双主题各配一版，满足 AA）+ `--viewport-*`（视口专用 token，明确「视口恒深色」或「随主题」——二选一，写进设计规范）。canvas 内取色统一走 `cssVar()`（SliceViewport 已有此函数，扩展使用即可）。配一条 grep 门禁进 CI（白名单 SliceViewport 过渡期）。

### P0-3 监控页主图：三量纲共一轴、无轴无网格、还会变形

**证据**：`Monitor.tsx:402` `<svg viewBox="0 0 720 184" preserveAspectRatio="none" className="h-44 w-full">`。
1. 进度 %（0–100）、MLUPS（0–max）、log₁₀|Δu|（−12~−6）三条线共用一个隐式 0–1 归一化，**没有任何 y 轴、刻度或网格**；用户看到的「绿线在紫线上方」不具备任何可解读语义；
2. `preserveAspectRatio="none"` + 高度压到 176px：**线宽在水平/垂直方向非均匀缩放**，波形越宽线越细，这是可视化硬伤；
3. 诊断卡里「质量守恒 / 能量守恒 = 未采集」两行是**永久死行**（`Monitor.tsx:297-298`）——没实现就别占位，占位就是欠账公示栏。

**整改**：改 `preserveAspectRatio` 默认 + 容器量宽；拆成 2×1 小倍数（small multiples：进度/速度一格、收敛对数一格），每格给 min–max 轴与 3 条网格线；死行删掉或实现（后端本就有 du/dT，质量守恒可由 rho 漂移近似）。这是监控页的门面，目前是全站最便宜的一块屏。

### P0-4 响应式：只有首页认真做过

**证据**：全站断点出现次数 = Home 9 + Docs 1，其余 **0**。
- `Monitor.tsx:477` 右栏写死 `w-[460px]`——1440 屏下主图剩 ~950px 勉强，1280 笔记本上进度大数字 + 图表被挤成一条；
- `Sampling.tsx` 左右两根 `w-64` 固定轨，中间 SVG 还要 `min-w-[640px]`——1280 屏横向溢出；
- `Workbench.tsx` 左 `w-60` 右 `w-80` 双轨同样不可收；
- `Setup.tsx` 表单侧栏同样定宽。

**判决**：内网工程工具可以不做手机端，但 **1366×768 是工程师笔记本的事实标配**，这不是边缘场景。目前实现等于「在开发者的 2K 屏上成立」。

**整改**：三个视图的侧栏改 `w-[320px] xl:w-[460px]` + `lg` 以下可折叠（Workbench 已有折叠机制，复用即可）；Sampling 两轨合并为单轨 + 抽屉。两天工作量。

### P1-5 反馈通道精神分裂：9 处原生弹窗 + 28 处静默吞错 + 1 处孤岛 toast

**证据**：
- `window.alert/confirm` ×9（Monitor AOT 导出失败、Setup 删除确认、工作区切换失败等）——原生弹窗与全站玻璃拟态语言严重打架，且阻塞线程；
- 28 处 `catch(() => {})` 静默吞错——Workbench 帧列表拉失败、色标拉失败等全部无声无息，用户面对的是「点了没反应」；
- Setup.tsx 里有一套自制 toast（`showToast`），其它页面没有——**反馈组件应该是基础设施，不是某个页面的私产**。

**整改**：全局 toast 服务（success/warn/error 三态，右下堆叠，复用 Setup 的视觉）；危险确认改对话框组件（`window.confirm` 的文案「删除该算例？其配置与输出目录将一并移除」值得保留，但承载要升级）；每个 catch 必须二选一：上浮 toast 或注释说明为何可忽略——这条要写成 lint 规则或 review checklist。

### P1-6 无障碍基本盘缺失

**证据**：全站 aria/role 合计 13 处（对比：按钮数量数百）；`outline-none` ×14 且多数未提供 `focus-visible:ring` 替代（YamlImportDialog:303 做对了，其他没跟）；`Segmented` 无 `role="tablist"`/`aria-pressed`；`Chip` 的状态语义（成功/告警）纯靠颜色——色盲用户无法区分「求解器已连接」和「求解器离线」之外的告警态。

**整改**：primitives 层一次性补齐（Button/Toggle/Segmented/Select 四个组件改完 = 全站受益）：focus-visible 焦点环、`aria-pressed`、状态 Chip 加图标前缀。一天工作量。

### P1-7 前端零测试 + 零错误边界

**证据**：`web/src` 无任何 `*.test.*`；全站无 ErrorBoundary——任何一页渲染抛异常就是白屏（监控页那个条件性 IIFE 注释里自己都承认差点踩过 hooks 陷阱，靠纪律活着）；Vite 无手动 chunk，Setup（2,311 行）+ SliceViewport 全部打进首屏 bundle。

**整改**（按性价比排序）：① `main.tsx` 加 ErrorBoundary + 降级 UI（半小时）；② vitest + testing-library 起步，先测三个纯函数重灾区：`histPath`/`decimate`/`seedHistoryFromLogs`（Monitor 的曲线重建，出错用户看不见但曲线是错的）、`normAssembly`（装配序列规范化，出错过期 YAML）、`buildLut`；③ 路由级 `React.lazy` 把 7 页切开。

### P1-8 WebSocket 无重连

**证据**：`api.ts:321` `openRunSocket` 只有 onclose 上报 `wsDown`，无重连逻辑。断网 10 秒恢复后，监控页永远停在「实时连接已断开」的 chip 上，用户必须手动刷新。

**整改**：指数退避重连（1s→2s→5s→10s 封顶），重连后服务端 snapshot 机制已支持无缝恢复（`run_manager.stream` 会先发 snapshot——后端都铺垫好了，前端就差这一口气）。

### P2-9 视觉细节清单（逐条可验收）

| # | 位置 | 问题 | 判词 |
|---|---|---|---|
| 1 | Workbench/Monitor | ◀ ▶ ❚❚ ⇤ ⇥ ⭳ ⭱ ⧉ 混用 9 种文本字形当图标 | 设计稿明明有 `console-icons.png` 图标表，交付时弃用。字形图标跨平台基线不齐，⭳⭱ 在部分字体缺字。换一套统一 stroke 图标（lucide 内联 SVG 即可） |
| 2 | Home.tsx `StatCard` vs primitives `Stat` | 同一产品两套统计卡，圆角/内距/字号各不相同 | 合并为一个组件，给 layout 变体参数 |
| 3 | index.css:126-139 `.theme-transition *` | 全站每元素 8 属性 transition 常驻 | 大 DOM 切主题会掉帧。改用 `html.theme-switching` 短暂挂类、transitionend 摘除 |
| 4 | index.css:101 `background-attachment: fixed` | 滚动强制重绘 | 视口大时滚动掉帧，改伪元素固定层 |
| 5 | Monitor.tsx:351 | 64px 进度大数字 + 4 行元数据堆叠 | 这块做得好，保留；但 `t s` 单位混在步数行里语义含糊 |
| 6 | Setup 模板常量 `CYLINDER_2D/3D` 缩进错乱（30-32 行 3 空格） | tsc 不报，但连模板数据都有格式噪声 | `ruff`/prettier 管不到 tsx，补 prettier 门 |
| 7 | Home Hero | 设计稿是富 3D 流场渲染，交付是牛顿迭代流线 SVG | **这个降级我接受**——零图片资源、随主题换色、几何严格同源（ψ=U·y(1−a²/r²) 注释写明了），是工程师的诚实。但底纹粒子点阵建议加 0.3s 延迟的 fade-in，消除首屏「平」感 |
| 8 | 全站 | 圆角混用 rounded-lg / 10px / 12px / 14px / 16px 五档 | 收敛到 3 档写进 tailwind token（card=16 已有，补 chip=8、modal=12） |

---

## 三、后端批判

先说清楚：**后端是这个仓库里纪律最好的部分**。以下几处是值得写进别的项目教材的：

✅ **进程隔离 + 退出杀树**（`run_manager._lifespan` / `taskkill /T /F`）——Windows stub 进程的孤儿问题有真实事故注释；
✅ **NaN 消毒层**（`_sanitise_progress`）——「恰好在最该看到异常的时候把监控页打崩」这条注释证明作者挨过打；
✅ **领域错误 → 422 结构化契约**（`main.py:49-69`）与前端 `ApiError.payload` 精确对形；
✅ **终态 run 收流**（`stream` 终态 return）——不吊任务；
✅ `/api/*` 未匹配显式 404 而不是 SPA 兜底——避免 `res.ok` 判定失效，细节到位。

但验收不放行，问题如下：

### P1-B1 `bridge.py` 1,024 行 god module

单位换算、YAML 生成、BC 覆盖、装配序列、kwargs 往返全在一个文件。仓库自己的 R18 写着单文件 ≤500 行——规则管 `src/` 不管 `frontend/`，但 1,000 行的「唯一可 import LBM 的地方」意味着每次算例契约变更都要在 5 个私有函数间穿梭。**拆**：`units.py`（LU↔SI）、`yaml_build.py`、`bc_values.py`、`roundtrip.py` 四块，`bridge` 只留门面。

### P1-B2 契约是「字符串协议」

`RE_MLUPS/RE_STEP/RE_VMAX…` 十个正则解析求解器 stdout，是文档写明的权宜（模块注释承认了），且 `RE_STEP = r"\bstep\s*[:=]?\s*(\d+)"` 会把日志里任何含 "step" 的数字行吃进来——今天没炸是因为日志措辞凑巧受控。**结构化钩子 `__LBM_PROGRESS__` 已经存在**，把 hook 模式转正为唯一通道、正则降级为 legacy 兜底并打 warning，给迁移一个 deadline。

### P1-B3 配置硬编码与版本漂移

- `main.py:77` CORS `allow_origins=["http://localhost:5173", …]` 写死在代码里——`settings.py` 就是干这个的；
- `main.py:43` `version="0.1.0"` vs `web/package.json` `0.8.0-beta.1` vs 状态栏 `APP_VERSION`——三处版本号两个值，验收时版本对不上就是事故预备役；
- `_now_iso()` 本地时间无时区标记，跨机读 runs JSON 时间不可比。

### P2-B4 其余

- **持久化全量重写**：每次生命周期事件把整个 run（含 200 条日志）重写 JSON。日志上限 2,000 条后每次 persist ~100KB，频率不高所以没炸，但改成日志追加 + 摘要单写更体面；
- **`GET /runs` 无分页**：长期运行数月后运行列表无限增长（前端 `max-h-44` 滚动掩盖了后端全量返回）；
- **切片 payload 用 base64 float32**（gzip 后 ~压缩率一般）：二进制响应（`application/octet-stream` + `Float32Array` 直读）可再省 ~33% 传输与一次 decode；
- **单用户无鉴权**：本机工具可接受，但 CORS 放行 5173 意味着恶意网页可打 `127.0.0.1:8000` 的写接口（DNS rebinding / CSRF 面）。加一个启动时生成的 token 进 headers，成本一小时。

---

## 四、整改路线（按优先级与代价）

| 优先级 | 事项 | 代价 | 验收标准 |
|---|---|---|---|
| **P0** | 字体自托管落地 | 0.5 天 | 断网环境下 DevTools 见 woff2 加载；数字列字体与设计稿一致 |
| **P0** | 数据线/视口 token 化 + grep 门禁 | 1 天 | `grep -rE "#[0-9A-Fa-f]{6}" src` 命中数 = 白名单数；浅色主题下 Monitoring/Sampling 图表对比度 ≥ AA |
| **P0** | 监控主图重画（小倍数 + 真轴 + 去掉 preserveAspectRatio="none"） | 1 天 | 三条曲线各有轴与单位；线宽均匀 |
| **P0** | 三视图响应式（1280 可用） | 2 天 | 1366×768 下 Monitor/Sampling/Workbench 无横向溢出 |
| **P1** | 全局 toast + 对话框替换原生弹窗 + 吞错清零 | 1.5 天 | `window.alert` 归零；每个 catch 有归属 |
| **P1** | a11y 补课（焦点环 / aria / 状态非纯色） | 1 天 | 键盘可完成新建算例→启动→停止全流程 |
| **P1** | ErrorBoundary + vitest 起步（3 个纯函数模块）+ 路由懒加载 | 1.5 天 | 渲染异常显示降级 UI；关键纯函数有回归网 |
| **P1** | WS 自动重连 | 0.5 天 | 断网 30s 恢复后监控页自愈，无需手动刷新 |
| **P1** | bridge 拆四模块 + CORS/版本号进 settings | 1 天 | bridge < 300 行；全仓 grep 无第二处版本字面量 |
| **P2** | 图标统一 / Stat 合并 / 圆角收敛 / transition 性能 | 1 天 | 设计走查零红项 |

合计约 **10.5 个工作日**，其中 P0 四项（4.5 天）建议合并为一个「验收整改包」一次交付复验。

---

## 五、结语

这个项目的文档纪律（DEVELOPMENT.md 十五条踩坑、每处修复都留「为什么」）是甲方见过的工程团队里前 10% 的水平——正因为如此，前端这份「设计系统建而不用、字体宣而不载、测试零蛋」的交付才更不可原谅：**你们知道正确做法，代码注释里到处都是证据，只是没有执行到底**。后端证明了这支团队会打硬仗；前端需要证明这支团队也会把「优雅」当成验收项而不是装饰。

复验时按第四节验收标准逐条对表。整改包交付后，本次评审结论可升级为「有条件通过 → 通过」。

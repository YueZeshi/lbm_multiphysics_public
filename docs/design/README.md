# LBM Console 设计资产

> 前端控制台（`frontend/web/`）的视觉设计资产：界面稿、图标、底纹、浅色主题取样，
> 以及双主题离散速度集矢量图。随仓库版本化，供前端实现与后续迭代对齐。
> 维护者：Sylvain (ZeshiYUE)

---

## 1. 目录

| 路径 | 内容 |
|------|------|
| [`console/`](console/) | 控制台界面稿（PNG，2× 导出） |
| [`velocity-sets/`](velocity-sets/) | 离散速度集示意图（16 个 SVG + 2 张总览板） |
| [`manifest.json`](manifest.json) | 资产清单：逐文件 md5 / 尺寸 / 速度集物理参数 |
| [`../../scripts/design/`](../../scripts/design/) | 速度集矢量图的生成脚本（**唯一来源**） |

设计源文件在 Ardot（`LBM Console · 首页模板 v2`，文件标识见 `manifest.json` 的
`source` 段）。本目录只存导出稿：改完设计稿请重新导出并覆盖同名文件，同步更新清单。

## 2. 界面稿

| 文件 | 尺寸 | 内容 |
|------|------|------|
| `console/console-home-v2-dark.png` | 2880×2200 | **首页模板 v2**（当前稿，按真实数据契约重做） |
| `console/console-home-v1-dark.png` | 2880×2200 | 首页模板 v1（首稿，仅留对照，**不要照它实现**） |
| `console/console-icons.png` | 2000×816 | 图标系统（导航六站 + 状态图标） |
| `console/console-patterns.png` | 2000×1830 | 底纹：晶格点阵 + 极光渐变 |
| `console/console-theme-light.png` | 2000×920 | 浅色主题取样板（同一版式的 light 取值） |
| `console/console-hero-art.png` | 1536×1024 | Hero 底图（AI 生成，**后续待替换**） |

## 3. 离散速度集

### 3.1 命名

`<速度集>-<主题>[-with-legend].svg`

- 速度集：`d2q9` / `d2q5` / `d3q19` / `d3q7`
- 主题：`dark` / `light`
- `-with-legend`：在 240×364 画布内自带三行图例色块（`q=0` / 高权重 / 低权重）；
  不带后缀者是 240×281 的纯示意图
- 单行 SVG、属性用单引号，可直接作为字符串贴进组件或设计工具

### 3.2 几何与权重（取自源码，非示意）

| 速度集 | 维度 | 用途 | cs² | 权重 | 承载 |
|--------|------|------|-----|------|------|
| `d2q9` | 2D | 流场 | 1/3 | 4/9；1/9 × 4；1/36 × 4 | LBM2D / LBM_ax 流场 |
| `d2q5` | 2D | 标量 | 1/3 | 1/3；1/6 × 4 | LBM2D / LBM_ax 的温度、组分、浓度标量场 |
| `d3q19` | 3D | 流场 | 1/3 | 1/3；1/18 × 6；1/36 × 12 | LBM3D 流场 |
| `d3q7` | 3D | 标量 | 1/4 | 1/4；1/8 × 6 | LBM3D 的温度、组分标量场 |

方向顺序与权重逐项核对过 `src/LBM/LBM2D/_initialize.py`（`e9/w9`、`e5/w5`）与
`src/LBM/LBM3D/_initialize.py`（`e19/w19`、`e7/w7`）；cs² 由权重自洽推出（`Σ w e_x²`）。
3D 两张图共用同一斜投影，该投影由 `scripts/design/search_projection.py` 数值搜索选定
（18 个方向的屏幕最小夹角 13.8°、指尖最小间距 23.2 px）。

### 3.3 配色

| 元素 | 深色 | 浅色 | 来源 |
|------|------|------|------|
| 高权重方向（轴向 / 面心） | `#5865F2` | `#4B56E8` | `--primary` |
| 低权重方向（对角 / 棱心） | `#00B0F4` | `#0891B2` | `--data-cyan` |
| 静止点 `q=0` | `#FFFFFF` | `#1A1D3A` | `--ink` |
| 静止点外环 | `#38419B` | `#B7BBF6` | 派生色 |
| 晶格辅助线 | `#2E3470` | `#DCE0F0` | 派生色（深色同 `--divider`） |
| 未使用格点（虚线） | `#3A4080` | `#C8CDE6` | 派生色 |
| 3×3×3 顶点（D3Q19 不使用） | `#5A62A8` | `#9AA0C4` | 派生色 |

色值取自 `frontend/web/src/styles/index.css` 的 token。**改主题 token 就要改脚本并重新
生成**，否则图与界面脱节。

### 3.4 重新生成

```bash
python scripts/design/gen_stencils.py                            # 写入本目录
python scripts/design/gen_stencils.py --out tmp/stencil-check    # 只校验，不动仓库
```

脚本打印几何自检（D3Q19 箭头长度 34.5–89.0 px、指尖最小间距 23.2 px）与每个文件的
md5 / 字节数。**不要手改 SVG**：手改既无法复现，也会在下次重跑时被覆盖。复核办法：
重跑脚本，比对 `manifest.json` 中记录的 md5——两者不一致就说明有文件被手改过。

论文配图是另一套资产：见 [`../figures/`](../figures/)（AI 生成示意图 + 视觉 QC 记录，
脚本在 `scripts/figures/`）。其中 `f01_lattice_velocity_sets` 与本目录的矢量图同主题——
前者定版面与风格，后者是可直接使用的精确几何。

## 4. 首页已落地（实现记录）

> 首页代码已落地并并入 `develop`；本节记录实现与仍然有效的边界约定。内容与
> `frontend/web/src/views/Home.tsx` 一一对应。

### 4.1 导航现在有七项

`frontend/web/src/App.tsx` 的 `TABS` 已在最前插入「首页」，`main.tsx` 把 `/` 重定向到 `/home`：

| # | 栏目 | 路由 | 备注 |
|---|------|------|------|
| 1 | **首页** | `/home` | 新增；六站入口卡的一级文案与本表 2..7 逐字一致 |
| 2 | 算例 | `/setup` | |
| 3 | 采样 | `/sampling-setup` | |
| 4 | 监控 | `/monitor` | |
| 5 | 后处理 | `/workbench` | |
| 6 | 曲线 | `/sampling` | |
| 7 | 文档 | `/docs` | |

页面结构（自上而下）：Hero → 工作流区头 → 六站入口网格（`xl` 六列，标号 01..06）
→ 统计条（`lg` 四列）→ 最近算例 / 快速开始 双栏。

Hero 是**纯 SVG 势流绕柱流线**（牛顿迭代解 `ψ = U·y·(1 − a²/r²)`）叠离散速度点阵，
**零图片资产**，颜色全部走双主题 CSS 变量 token —— 设计稿里的 Hero 底图因此不是必需项。

### 4.2 页面数据都有出处

| 版块 | 数据来源 | 实现取用 |
|------|----------|----------|
| 算例总数 / 运行中 / 最近算例 | `GET /api/cases` → `CaseSummary[]` | ✅ `status` / `name` / `updated_at` |
| 求解器「已连接 / 离线」 | `GET /api/health` → `solver.available` | ✅ |
| 求解器「Taichi 已安装 / 缺失」 | `GET /api/system/info` → `taichi_installed` | ✅ |
| 数值格式徽标（如 AB / BGK） | `CaseSummary.streaming` / `.collision` | ✅ 大写拼接 |
| 数值格式副文案 `{dim}D · 后端 {arch}` | `CaseSummary.dimension` / `.arch` | ✅ |
| 当前工作区 | `GET /api/system/workspaces` → `active` | ✅ 取路径末段 |
| 快速开始模板 | `Setup.tsx` 的 `CYLINDER_2D` / `CYLINDER_3D`（**只有这两个**） | ✅ 两个按钮 |
| 单次运行实测 MLUPS | `RunSummary.mlups`（`GET /api/runs`，**仅运行中有值**） | ⬜ 首页未用 |

⚠️ `GET /api/system/info` 要跑 GPU 探测，**耗时明显长于普通请求**。实现里因此分了
`loading / ok / fail` 三态：探测期间显示「探测中…」而不是误报「未检测到」。

### 4.3 已知边界（改动时别越界）

- **不要画趋势线**：`CaseSummary` 与 `RunProgress` 都不带时间序列，序列数据要走
  `GET /api/fields/{case_id}/frames`——那是后处理与曲线栏的职责。v2 稿与实现里都没有 sparkline。
- 物理模块只有四个：`temperature` / `chemistry` / `porous_media` / `radiation`
  （**没有 IBM**，进展见 [`../dev/dpm-experimental-decision.md`](../dev/dpm-experimental-decision.md)）。
- **版本号漂移已修**：`App.tsx` 状态栏原先硬编码 `LBM Console v0.1`，现改为
  `import { APP_VERSION } from "./lib/version"`，值由 `vite.config.ts` 在构建期从
  `frontend/web/package.json` 注入（`define.__APP_VERSION__`）⇒ **`package.json` 是唯一真值**。
- 浅色主题仍未做完整浅色首页。Hero 若要换成设计稿的位图，替换 `Home.tsx` 的
  `HeroFlow` 一个函数即可，不影响版式。

### 4.4 验证入口

- 前端门禁：`npm run typecheck` · `npm run build` · `npm run i18n:check`
  · `npm run i18n:check-bare` · `frontend/check_connectivity.py`。
- 首页文案三语齐全（zh / en / fr）；中文键在声明处登记、只在渲染处调用 `t`。
- 浏览器可视化验证另需人工或工具完成：静态门绿不等于版式已验证。

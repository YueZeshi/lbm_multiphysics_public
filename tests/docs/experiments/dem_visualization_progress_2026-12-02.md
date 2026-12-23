# DEM 可视化最新进展（2026-12-02）

> 口径：以下结论均绑定当前仓库 `develop` 树的实测提交与落盘证据；读数来自证据 JSON / 门报告，不从图像取数。
> 最新提交：`4b1784011`（2026-12-02，流场+颗粒联合 GIF）；上一提交：`a8f1e1ee6`（S 形管道纯 DEM）。

## 1. 最新：2D 流场 + DEM 颗粒联合动画

![2D LBM 流场 + DEM 颗粒耦合动画](../../../docs/figures/dem_flow_coupled_2d.gif)

| 项 | 内容 |
|---|---|
| GIF | `docs/figures/dem_flow_coupled_2d.gif`，64 帧 / 1056×572 / 3,515,928 B / 8 fps |
| 算例 | `configs/dem_flow_coupled_2d.yaml`，`basic.dimension: 2`、`arch: cpu`、`demModel.coupling.mode: one-way` |
| 流场 | 左入口 `u=0.2 m/s`、右出口定压、上下壁面；80×40 格，`dx=1e-4 m`、`dt=1e-5 s`、`endTime=0.02 s`；`nu=3e-5 m²/s`（tau≈0.59） |
| 生成脚本 | `scripts/figures/make_dem_flow_gif.py`：每 32 步回读 `lb.v` + `dem.pos`，LU→SI 用 `u_ref=dx/dt`，不改求解器内核 |
| 验证脚本 | `scripts/experiments/verify_dem_flow_gif.py`；证据 `tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json` 与 `..._verify_2026-12-02.json` |

**验证读数（验证树 `4b1784011`，2026-12-02）**：8 项全 PASS。
- GIF 重生成后与原文件 SHA256 逐字节一致；64 行帧表与 `n_frames` 一致，帧步连续 `0,32,…,2000`；
- 首/中/末帧同时含流场与 12 个颗粒；`u_max=0.20–0.4336 m/s`，`rho=0.9728–1.0382`，全帧 finite；
- 耦合非 off 且真生效：coupled 探针 `Δvx=+1.14e-6 m/s`，`mode=off` 对照为 `0.0`；one-way 反作用冲量 0（符合语义）；
- `--check-config` / `--verify` / `make lint` exit 0，`tests/dem/test_dem_coupling.py` 4 passed。

**边界（非缺陷）**：2D-only、CPU、单向（仅流→颗粒拖曳）。颗粒密度比约 2083、响应时标 ≫ 0.02 s 运行时长，拖曳量级很小；画面中颗粒位移主要来自注入初速与重力，**不作定量阻力对标**。3D/ax、温度/组分/热解、双向反作用均不在本轮。

## 2. 上一项：2D S 形管道复杂几何 DEM（纯 DEM）

![2D S 形管道 DEM 粒子轨迹](../../../docs/figures/dem_s_pipe_2d.png)

| 项 | 内容 |
|---|---|
| 图 | `docs/figures/dem_s_pipe_2d.png`，S 形双壁 + 中心线 + 48 颗粒终态 |
| 算例 | `configs/dem_s_pipe_2d.yaml`，`demModel.walls.geometry.type: pipe`，`coupling.mode: off`（几何与耦合互斥） |
| 门 | `tests/dem/test_s_pipe_walls.py`；证据 `tests/docs/experiments/dem_s_pipe_2d.json` |
| 读数 | 验证树 `2ead55474`：48 粒子 / 900 帧，逐帧 `max(|s|+r−W)=1.97e-16 m`（阈值 3.5e-6 m）、NaN 帧 0、质量漂移 0、出口通过 45/48=0.9375；`DEM_GATES=1 pytest tests/dem` 61 passed |

## 3. 更早：检验机制与耦合通道状态图

![DEM 检验机制与 2D 自由落体实例](../../../docs/figures/dem_verification_2d_2026-12-01.png)

![DEM 耦合通道状态](../../../docs/figures/dem_coupling_status_2026-12-01.png)

- 检验图：`tests/docs/experiments/dem_freefall_2d_trace_2026-12-01.json` 与门台账；2D 共 12 门 / 61 check（绑 `f5f593335`）。
- 耦合状态图：DEM 与 LBM 流场单向/双向已通（2D 有门，3D 同路径无专门门）；热/组分/辐射/热解仍未接。

## 4. 文件清单（可直接打开）

- 最新 GIF：`docs/figures/dem_flow_coupled_2d.gif`
- S 管 PNG：`docs/figures/dem_s_pipe_2d.png`
- 检验图：`docs/figures/dem_verification_2d_2026-12-01.png`
- 耦合状态图：`docs/figures/dem_coupling_status_2026-12-01.png`
- 证据 JSON：`tests/docs/experiments/dem_flow_coupled_gif_2026-12-02.json`、`tests/docs/experiments/dem_flow_coupled_gif_verify_2026-12-02.json`、`tests/docs/experiments/dem_s_pipe_2d.json`
- 复现脚本：`scripts/figures/make_dem_flow_gif.py`、`scripts/figures/make_dem_s_pipe_figure.py`、`scripts/experiments/verify_dem_flow_gif.py`

> 复现命令（Windows，仓库根）：`.venv/Scripts/python.exe scripts/figures/make_dem_flow_gif.py`；复核：`.venv/Scripts/python.exe scripts/experiments/verify_dem_flow_gif.py`。

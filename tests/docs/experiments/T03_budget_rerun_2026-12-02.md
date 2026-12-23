# T03 预算全时长重跑与 T05 归一复核（2026-12-02，本机 LBM 树）

> 本机路径仅作事实引用，跨机器不通用。配置/产物/脚本均未提交，按既有口径不算已发布事实。

## 1. 目的与设置

原 `configs/cf_t03_2026-12-02/T736_p3_budget.yaml` 与 `runs/cf_t03_2026-12-02/` 在本机当前树不存在（git 全历史亦无）。为复核 T03/T05 负面结论，以 `configs/sup_2026-11-04/e1b_736.yaml` 为模板重建同名配置：736 K p3、DX=0.001 m、DT=0.0025 s、endTime=650 s，cuda，物理/化学/辐射与基线一致；新增 `checkpoint.interval=5`、全局积分 `rho` 与 `N2.S`、出口 `rho` 采样；采样间隔 5 s。

生成脚本：`_tmp/make_t03_budget_cfg.py`（注意 ruamel 写出必须 `encoding='utf-8'`，否则 em dash 变 GBK 0xa1，check-config 报 UnicodeDecodeError）。

- `--check-config`：PASSED
- `--preflight`：PASS（grid 54×300×1，JIT 0.60 GB，可用 4.42/15.31 GB，GPU 36 °C）
- 10 s 冒烟：step_0004000，t=10.0025，exit 0

## 2. 全时长运行

命令（工作目录为本机 LBM 仓根）：`.venv/Scripts/python.exe -X utf8 src/cli.py -c configs/cf_t03_2026-12-02/T736_p3_budget.yaml`，18:07:57 启动，18:43 完成：`step_260000`、t=650.0025 s、vmax=0.04698、tmax=736.088 K、`RUN_EXIT=0`。

产物：`runs/cf_t03_2026-12-02/T736_p3/`（CSV）、`runs/cf_t03_2026-12-02/checkpoint_T736_p3/`（每 5 s）、日志 `runs/cf_t03_2026-12-02/T736_p3_budget_run.log`。

## 3. T03 直接质量账（格子质量口径）

`M_s = Σ(wood+intermediate+char)·环体积`、`M_g = ∫rho·环体积`；入口/出口通量由 5 s checkpoint 的 `rho`、`v[:,:,1]` 按 `2πr·dx²/dt` 梯形积分（自动采样器 `inlet_flux rho` 在低面恒为 0，不用）。初值 `M0 = 8.153820876e−03`。

| t (s) | ΔM | Fnet | 残差 | 相对初值 |
|---:|---:|---:|---:|---:|
| 25 | +2.34e−05 | +6.69e−05 | −4.35e−05 | 0.53 % |
| 75 | +1.83e−05 | +6.84e−05 | −5.01e−05 | 0.61 % |
| 125 | −1.80e−04 | −2.53e−04 | +7.36e−05 | 0.90 % |
| 255 | −2.42e−03 | −3.32e−03 | +9.03e−04 | 11.07 % |
| 400 | −3.88e−03 | −5.14e−03 | +1.27e−03 | 15.55 % |
| 550 | −4.16e−03 | −5.53e−03 | +1.37e−03 | 16.85 % |
| 650 | −4.16e−03 | −5.52e−03 | **+1.36e−03** | **16.71 %** |

结论：重跑后直接与通量比较仍不闭合（原报告 18.32 %）。源项单位纠正（非 FIX `sp_dS` 是 ΔY，kg/m³ 需乘 `lam=P0/(R·T)`）只解释反应源账 `drho = −Σsp_FIX_dS`（逐格恒等），不足以消除该残差。按物理 `rho·lam` 改记账试算残差反而扩大到 37.2 %（t=650），不能简单乘 `lam` 了事。T03 判据维持「未闭合，待定位」；求解器化学不改。

## 4. T05 组分归一复核

同一数据：t=0 raw ΣS=1、闭合误差 0；t≈60 raw mean 0.97635、min 0.96495、max 1.0、max|偏离| 3.50 %；t≈120 raw mean 0.98172、min 0.90226、max 1.04101、max|偏离| 9.77 %；t≈650 raw mean 0.97571、max|偏离| 3.56 %。归一 `Y=max(S,0)/Σmax(S,0)` 后 `ΣY≡1`，全程无负值、无 `Y_k>1`。原报告的 9.8 % 是把未归一输运场当质量分数，负面结论撤回。

## 5. 脚本与复现

- `_tmp/analyze_t03_t05_rerun.py`：质量账 + T05 诊断，输出 `_tmp/t03_t05_rerun_report.json`。
- `_tmp/analyze_t03_lam_budget2.py`：格子/物理两种记账对照。
- `_tmp/source_balance_check.py`：逐格核查 `drho = −Σsp_FIX_dS` 与 `Σgas_sp_dS≈−Σsolid_sp_dS/lam`。
- `_tmp/cum_source_check.py`：checkpoint `drho` 时间积分（仅诊断，采样稀疏，不能代替每步账）。

以上脚本均在 `_tmp/`，不入库。
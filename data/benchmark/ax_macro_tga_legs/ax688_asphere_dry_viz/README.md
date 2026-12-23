# ax688_asphere_dry_viz — 旗舰腿 1200 s 复跑 + OF/Park 对比可视化（）

`park_macro_ax_m3_688_asphere_dry`（Park 25.4 mm 干木球、炉温 688 K）在
`feat/ax-porous-eigenmode`（@53920852 之后 = A1 修复、#17、A19、A22-derived-OFF
等全部在位）上的完整 1200 s 复跑，附三源对比图（OF full3D + Park 实验）。

## 运行口径

| 项 | 值 |
|---|---|
| 配置 | `configs/_ax688_asphere_dry_viz.yaml`（= 旗舰配置，仅改输出：vtk 帧 20 s、
       采样目录改名；`scalarStreamMode: 20`、DT=1e-3、41×68、analyticSphere） |
| 代码 | 分支 `feat/ax-porous-eigenmode`，提交 53920852 之后 |
| 运行 | `.venv/Scripts/python.exe -m cli -c configs/_ax688_asphere_dry_viz.yaml`
       （CPU 串行，`OMP_NUM_THREADS=1`；全程 10698 s ≈ 3 h，MLUPS 20.6） |
| m0 | **5.4056e-3 kg**（wood 积分 t=0；vs OF 5.4261e-3 = −0.4%，PLIC 体素化） |
| 采样 | 5 s 间隔；`*_S_global_integral` = 环加权 kg；点探针 = 物理量 |

## 对比读数（判据与 `scripts/cases/of_macro_tga_anchors.py` 同源）

| 锚点 | LBM ax（本腿） | OF full3D | 备注 |
|---|---|---|---|
| te（wood≤0.10·m0） | **526.3 s** | 369.7 s | 1.42× 偏慢（家族已知方向） |
| te（wood≤0.50·m0） | 351.5 s | 262.9 s | 1.34× |
| te（Y_solid≤0.90） | 256.6 s | 199.5 s | 1.29× |
| char_final @1200 s | **0.1827** | 0.2302 | LBM 尾段仍 +0.5 %/100 s 爬升
                     （未平台化）⇒ 窗口受限；Park 实验终态 ≈0.27 |
| TS_center 峰值 | 666.5 K | 948.3 K | LBM 无 R3 放热尖峰（已知欠耦合签名）；
                   LBM 终值 666 K ≈ Park 实验终值 ~675 K |
| TS_surface 峰值 | 599.3 K | 817.3 K | 外壳偏冷 ~90 K（台账 C6/D2 家族签名） |

`figures/`：`fig_mass_loss`（质量曲线+te 锚点）、`fig_char_yield`、
`fig_temperature`（2×2 探针）、`fig_field_thermal`（TS/TF/速度场 @100/300/600 s）、
`fig_field_flow`（流线）、`fig_field_multiphysics`（TS/TF/wood/char/tar/速度场
六行面板 @200/500/900 s， 补）；`readouts.txt` 为上表的脚本输出。

## 复现

```bash
OMP_NUM_THREADS=1 .venv/Scripts/python.exe -m cli -c configs/_ax688_asphere_dry_viz.yaml
.venv/Scripts/python.exe scripts/cases/plot_ax688_of_benchmark.py \
    --sampling sampling_ax688_viz --vtk vtk_ax688_viz \
    --out output_ax688_of_compare --times 100 300 600
```

VTK 全场帧（61 个 `.vts`，20 s 间隔，pyvista 可读）体积大不入库，按上行重跑生成。

## 与 归档战役的口径差（勿直接互比）

归档腿（本目录其余子目录）生成于 `feat/of-macro-tga-ax-bench` @1bf622d5，
先于 A1 壁面记账修复/#17/A19 落地，且部分诊断腿配置字段与旗舰配置不同
（本腿 m0=5.4056e-3 vs 归档 surf_ofgas 5.2711e-3）。跨腿引用数字一律以
`tests/docs/experiments/of_macro_tga_benchmark.md` §38 为准；
与 OF 的同判据对比以本 README 表为准。

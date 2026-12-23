# Park3 v1 跨温度曲线核查（）

## 结论

严格同参复现仍不能成立：没有运行到峰值的**有效 v1 跨温结果**。此前曾根据现存信息构造候选 T688 参数集并启动短跑，约 120 s 后因不能证明参数确属 v1 而主动停止；该 run 不能回答用户问题，也不能作为 v1 结果。

当前能给出的结论：唯一完整且经三方指标脚本核验的 v1 腿是 736 K。其峰时恰好接近 OF，不代表其他炉温也已验证。既有其他温度曲线可以作模型背景，但均非可证的 v1，同参泛化尚未判决。

## 用户提示 benchmarks 后的配置检索

对 `benchmarks/park3_ax/` 做递归 YAML 检查后，文件集合包括 `ax_T736_park3.yaml`、`ax_T736_park3_test1.yaml`、Darcy/h-μ 参数扫描及 `tscan_oflatt` / `tscan_ofeucken` 系列；不存在 v1 专属 YAML。全目录搜索 `ax_T736_park3_v1` 的唯一命中，是 `benchmarks/park3_ax/ax_T736_park3.yaml` 中 output/sampling/checkpoint 路径指向 `runs/benchmarks/park3_ax/ax_T736_park3_v1/...`，不是参数文件。该 YAML 自述是 paperprop/radiation-area-fix 温度扫描；活跃物性与 v1 旧物性不同。`runs/.../ax_T736_park3_v1/snapshot.yaml` 也未落盘。

另外审查了 `git fsck --no-reflogs --unreachable` 所列不可达提交的 benchmark 树，包括 v1 首次 benchmark 提交 `13ff23443d1b3ca115c24b3d62c5502b6eaccade` 及 OF-lattice 提交 `77c6f0c90d12e787567b7ec84900a4b1fb7a9cc7`：仅含 `ax_T736_park3.yaml`、test1 和扫描 YAML，没有 v1 YAML。`13ff23443d1b3ca115c24b3d62c5502b6eaccade` 日期为 22:16:40 +08:00；文件本身注明从 paperprop/radfix 生成，故即使它与 v1 共享旧固相 cp/k，也不是 v1 的可信完整定义。

## 可确认的 v1 与不可确认范围

历史记录可确认 v1：736 K；旧固相 `cp` wood/intermediate/char=`2400/1500/1500` J·kg⁻¹·K⁻¹、`k=0.25/0.20/0.20` W·m⁻¹·K⁻¹；运行 800 s、`DT=0.005 s`、5 s 采样。但不能完整确认气相输运、辐射/发射率、全部动力学、边界/初始化及其余配置。后续的 `benchmarks/park3_ax/ax_T736_park3.yaml` 活跃固相物性是 cp=`1800/1054/1054`、k=`0.341/0.156/0.156`，且来自 paperprop/radfix，不能替代历史 v1。

另外查到 `runs/benchmarks/park3_ax/tscan_v1/T688_park3_v1/` 这条“名字带 v1”的短腿，但 `TS_center_point.csv` 只有 0–120 s 的 25 个时间样本，checkpoint 仅 step 0/10000/20000，没有 YAML 或 manifest；不够覆盖该炉温完整反应峰，也不能证明完整参数与 v1 相同。`T783_park3_v1` 下曾有的候选配置实际写明来源于 paperprop/radfix，已清理掉空配置桩，不作为复现证据。

## 曲线比较：唯一有效的 v1 是 736 K

`scripts/experiments/compare_park_macro_tga_scan.py` 使用显式 v1 采样路径重新验证：`--temperatures 736 --lbm-dir 736=runs/benchmarks/park3_ax/ax_T736_park3_v1/sampling`。summary 显示 161 个采样点、终点 800 s、truncated=false、missing=[]。指标如下：

| 736 K 指标 | LBM v1 | OF ax | OF 3D | Park 实验 |
|---|---:|---:|---:|---:|
| 中心温度峰值 (K) | 786.92 | 958.914 | 948.929 | 794.401 |
| 峰值时间 (s) | 325 | 326 | 331 | 434.92 |
| 终点转化率 (%) | 79.0806 | 78.7232 | 78.7618 | 78.90 |

所以 v1 对 OFax 的峰时只差 −1 s，但峰温低约 172 K；对 Park Fig.3 实验峰温相差约 −7.48 K，峰时早约 110 s。最终转化率与 OF/实验接近；不同指标的吻合不可互相替代。

其他温度 LBM 曲线并非同一可信度，应逐档看来源：

- 图中 688 K `822.1 K @ 295 s` 的完整曲线来自 OF-lattice scan，不是 v1。另有一条独立的 `T688_park3_v1` 命名短腿，只到 120 s；该短腿没有进入图中的完整峰温曲线。
- 633 K 只有 0–30 s LBM 短腿，标注为 incomplete；不能读作全程峰值。
- 783/831 K LBM 曲线属 OF-lattice/property scan；它们与 736 v1 有明确物性差异，不是 v1。
- 879 K LBM 腿已发散，无效。

OF-lattice 688 K 曲线峰值 822.1 K @ 295 s；OFax 同温峰值 993.9 K @ 447 s，峰时差 −152 s、峰温低约 172 K。这只能描述 OF-lattice 物性家族，**不能作为 v1 跨温结论**。v1 命名的 T688 短腿截至 120 s，未覆盖该峰，不能回答近峰时对齐是否复现。

## 图表与复核

- 多温度背景图：`runs/benchmarks/park3_ax/sensitivity_comparison/t736_v1_and_multitemperature_context.png`；红色 736 K 是唯一完整 v1 曲线；蓝色 688/783/831 K 为 OF-lattice 家族、不是 v1；橙色 OF；OF 温度冻结尾段已 mask。633 K LBM 标注为 only through 30s，不报 peak。独立的候选 T688 v1 命名短腿不在图中。失重曲线按各自数据期限绘制，不把不同结束时刻当成同一终值。
- 多温度图脚本：`scripts/experiments/plot_ax_park3_v1_multitemperature_context.py`。
- 736 K 三方图：本机 `runs/benchmarks/park3_ax/sensitivity_comparison/v1_3way_final/park_macro_tga_3way_T736K.png`，由受审计三方工具生成。
- 全温 OF/实验数据与端点口径：`tests/docs/experiments/ax_macro_tga_3way_reference.md`；paperprop/radfix 温度扫描来源：`tests/docs/experiments/ax_tscan_overlay.md`。

## 688/736 K 同一 OF-lattice 生成族的实际曲线（非 v1）

配置头声明这两档由同一 OF-lattice 生成族构造；炉温档位对应的运行时长和输出路径不同。读取 688 与 736 配置注释和活动物性，能确认它们是同一 OF-lattice arm，但本次没有做全配置活动键自动 diff，因此不夸称唯一改动只有炉温。

用现存采样重算全局转化率 `X=1−(wood+intermediate+char)/m0`：

| 炉温 | LBM OF-lattice 中心峰 | OFax 中心峰 | LBM 相对 OFax | LBM 末转化率 |
|---:|---:|---:|---:|---:|
| 688 K | 822.12 K @295 s | 993.9 K @447 s | −171.8 K / −152 s | 78.6782% |
| 736 K | 904.72 K @185 s | 958.91 K @326 s | −54.2 K / −141 s | 80.9510% |

这组 OF-lattice 参数在 688 和 736 K 两档都未重现旧 v1 的近峰时对齐；温度升高后峰温差缩小，但峰仍早约 141 s。旧 v1 736K 自身则为 786.92K@325s，对 OFax 958.91K@326s 是 −172K/−1s。**新 OF-lattice 736 曲线不可代替旧 v1 736 曲线**。以上采样时长分别为 688K 1200s（241 点）、736K 800s（161 点）。

旧 v1 736K 唯一完整腿与同温 OFax 的对照仍见上文；旧 v1 完整原始 YAML 未找回，故不存在可证的 v1 688K 实跑。若用户指的是 OF-lattice 族，则目前可继续扩展该族其他档位；若指旧 v1，则需其原始配置/manifest 后才能同参复跑。



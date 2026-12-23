# 配置批量更新：把"继承默认值"改成"写在文件里"（）

分支 `feat/ax-reaction-base`。**160 份配置，307 行插入，0 行删除、0 行修改。**

---

## 0. 先说普查结论：**按当前接口，没有任何配置是坏的**

```
configs scanned: 203   (unparseable: 0)
  HARD 加载不了 / 已退役键       : 0     ← pyroMassSourceCap / TCalib 均已清干净
  KEY   basic 未注册键           : 0     ← 无拼写漂移
  MODE  scalarStreamMode 非法    : 0     ← mode 动物园已删，键缺省即 20
  SNAP  snapshot.enabled=true    : 0     ← 203 份都有 snapshot 块但一份都没开，纯路径
  ARCH  arch=gpu（本机无 dGPU）   : 36    ← 运行期旋钮，按你的决定不动
  PIN   热解产气源未显式钉位      : 172   ← 唯一有实质内容的一类
```

所以"批量更新"的真实对象只有一类：`pyroMassSource` / `pyroMassSourceEnthalpy`
自 A19 起在 ax 上默认 **ON**（`_core.py:417`），而 150 份 ax 归档腿没写这两个键 ——
今天重跑会**静默换物理**。这一点我在薄层算例上已经实测到：加载器每次都打
`strict pyrolysis mass source: True (basic.pyroMassSource unset = default)`。

---

## 1. 写了什么

在每份 ax 配置的 `basic:` 里，`flowFormat` 之后插入两行：

```yaml
  pyroMassSource: true          # today's effective default (ON since the A19 merge); written explicitly so the behaviour cannot drift with the default
  pyroMassSourceEnthalpy: true  # same: the birth-enthalpy companion of the mass source
```

**写的是今天的有效值 `true`，所以物理一个 bit 都不动**；改变的只是行为从
"继承一个会变的默认值"变成"写在文件里"。

三条分支规则（`apply_config_pins.py::plan`）：

| 配置现状 | 动作 | 份数 |
|---|---|---|
| 两个都没写 | 补齐两个 | 147 |
| 只写了 `pyroMassSource: true` | 补 companion（今天物理不变） | 13 |
| 写了 `pyroMassSource: false` | **一律不碰** | 10 |
| 两个都显式写了 | 不碰 | 4 |
| 非轴对称 | **不碰**（该键对 2D/3D 惰性，写进去 loader 会告警 "ignored"） | 29 |

**为什么 `false` 的那份不补 companion**：那会造出"质量源关、出生焓伴生开"这个组合，
框架从来没在那个状态下跑过。宁可留一个未钉位的 companion（今天仍是默认 ON），
也不写出一个自相矛盾的配置。

收尾账（无未解释项）：**剩 26 = 23 份非轴对称 + 3 份 `pyroMassSource: false`**。

---

## 2. 物理中性：**实测**，不是推理

`scripts/experiments/pin_physics_ab.py`，同一配置跑两遍（一遍带钉位、一遍删掉那两行），
比 6 条采样序列 + **末帧 checkpoint 的全部 130 个场**：

```
config configs\compare_ax_pyrolysis.yaml   pin lines stripped: 2
  sampled series : 6
  checkpoint     : step_0002000.npz  130 fields
    Char / Interm / N2 / Syngas / Tar / Wood_S_global_integral.csv   6/6 IDENTICAL
    FINAL CHECKPOINT (all fields)      a954597ed6f1c6bf  a954597ed6f1c6bf  IDENTICAL
VERDICT: pins are PHYSICS-NEUTRAL (bit-identical)
```

机制上也只有一行：写 `true` 走 `set_pyro_mass_source(True)`，而构造函数本来就是
`self._pyro_mass_source_strict = True`。

⚠ **这台仪器自己出过两次空洞绿灯，都已修掉**（值得记下来）：
1. 第一版挑的 `compare_ax_pyrolysis.yaml` **没有 `sampling:` 段** ⇒ 比对集为空，
   打印出 "bit-identical"。现在**读到 0 条序列就判 INCONCLUSIVE 并 exit 2**。
2. 第二版 checkpoint 的 `interval` 设成 999999999 ⇒ 只在 step 0 触发 ⇒ 比的是
   **初始态**，恒等是废话。现在 interval 取 `endTime`，帧落在末帧。
   仓里那句「门出了绿判据之前，先问它是否读到了东西」，这两条都是同一族。

---

## 3. 顺带发现并修掉的一个工具缺陷

`apply_config_pins.py` 第一版**漏掉了 2 份配置**（`ax688_long1200_ofEa`、
`ax688_long1200_ofEa_solidconst`）：它们的 `basic:` 后面紧跟一段**顶格注释块**，
`basic_block()` 用"第一个无缩进的非空行"判块尾，注释块被判成了块外 ⇒ 整块被当成空的。
`indent_of()` 同一个坑（取块内第一个非空行 = 顶格注释 ⇒ pad 为空 ⇒ 所有键正则失配）。
两处都改成"跳过空行与注释行"后才正确。

这不是配置的问题，是**仪器自己带病**——而且它安静地少做了两份，正是"批量改动"最该怕的
那种失败（覆盖率不足却不报错）。

---

## 4. 其他道次

| 门 | 读数 |
|---|---|
| `git diff --numstat configs/` 逐文件核对 | **160 份全部 insertion-only**，0 删除、0 修改 |
| YAML 全量解析 | 203/203 |
| `--check-config` 抽样 12 份（跨 TGA/薄层/poi/park_macro/biomass/legacy/…） | **12/12 PASSED** |
| ruff `--select F821,E9` + `_gbk_print_scan.py`（3 个新仪器） | 全绿 |

`arch: gpu` 按你的决定**未改动**——本机跑用 `cli --arch cpu` 覆盖。

---

## 5. 产出与复算

| 文件 | 性质 |
|---|---|
| `scripts/experiments/config_interface_census.py` | 接口普查仪器（可重复，只读） |
| `scripts/experiments/apply_config_pins.py` | 钉位应用器（三分支规则、幂等、逐行插入） |
| `scripts/experiments/pin_physics_ab.py` | 物理中性 A/B 门（含"读到东西"自检） |

```powershell
$env:PYTHONPATH='src'
python scripts/experiments/config_interface_census.py                 # 普查
python scripts/experiments/apply_config_pins.py                       # dry run
python scripts/experiments/apply_config_pins.py --apply               # 应用（幂等）
python scripts/experiments/pin_physics_ab.py configs\compare_ax_pyrolysis.yaml
```

**未提交**（160 份配置的工作树改动 + 新仪器都在本地，等你 review）。
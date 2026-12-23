"""门：ax + AB 流送 + BGK 碰撞路径上的「密度账 / 容量账」逐站点清单与一致性。

背景（books.md 是同一件事的报告面）：ax 气相有两本密度账在同时流动——

    rho_lat    : `LBM.rho`，TF/sp 分布的归一化密度场（lattice 量，归档腿 ≈ 1）
    rho_phys   : `LBM._rho_phys(i,j) = rho_lat * P0/(R*T)`，kg/m3（gasState 武装时）

固相有三本容量账：

    rhos(t)                  : 每条 `evolution` 刷新周期写回的瞬时表观密度
    rhos_ref                 : t=0 冻结的种子（`LBM_ax/_io.py:188` 只播种一次）
    solid_capacity_model*rhos: 三条体积热源（换热/辐射/反应热）的分母

三条腿（task-5 指定）：

G1  静态门：把 `src/LBM/LBM_ax/*.py` + `src/LBM/common/_thermal_base.py` 里所有
    「乘法站点涉及 rho / rhos / rhos_ref / _rho_phys」的位置钉成显式 allowlist，
    新增或删除站点都必须来改这张表（并同步 books.md）。这是把当前划分**钉住**，
    不是断言它正确。
G2  运行时：均匀温度、无反应、gasState 武装时两本账的关系。关键判据是参考态
    `P0/(R*T) == 1` 处 `_rho_phys` 必须逐位等于 `rho_lat`（相对 <1e-12）；其余温度
    只允许一个因子 `P0/(R*T)`，且该因子只由 T 决定（这是后面 T 扫描的基准）。
G3  三处容量一致性：从真 kernel 反解「换热 / 反应热 / 辐射」三处实际除的那个 C，
    打印并比较；外加两条 xfail(strict) 登记当前**不成立**的契约
    （capacityReference 对 ax 无消费者；导热分母用冻结 rhos_ref 而三源用瞬时 rhos）。

本文件只读代码；不改 src。道次：`pytest tests/axisym/test_ax_thermal_books.py -q`。
"""

import ast
import pathlib

import numpy as np
import pytest
import taichi as ti

from LBM.common._thermal_base import quartic_exchange
from LBM.LBM_ax import LBM2DAxialSolver
from LBM.LBM_ax._step_sources import fluid_capacity
from LBM.util.flag import BC, BC_FLOW, COLLISION_MODEL, STREAMING_MODEL

ROOT = pathlib.Path(__file__).resolve().parents[2]
NR, NZ = 12, 8
CELL = (3, 3)

P0 = 101325.0
R_GAS = 296.945          # N2: 8.314462618 / 28e-3
T_REF = 250.0
T_SCALE = 2050.0

EPS = 1e-12

# ─────────────────────────── G1: 站点 allowlist ───────────────────────────
# 键 = (文件, 账标签 token, 乘数表达式)。表达式由 `ast.unparse` 规范化，因此
# 重排版/移动行不会误报，但新增一个乘 rho/rhos/rhos_ref/_rho_phys 的站点一定会
# 报红（这正是门的意义：改账的人必须同时改 books.md）。
BOOK_SITES = (
    ('src/LBM/LBM_ax/_chemical.py', 'rhos', 'cp_s * rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_chemical.py', 'rhos', 'rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_collision.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_collision.py', 'rho', 'ti.max(rho, EPS)', 'rho:lattice'),
    ('src/LBM/LBM_ax/_core.py', 'rho', 'self.rho[i, j]', 'rho_phys:definition'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho * 2.0', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * rho * 6.0', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'r * self.LBM.w9[k] * rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self.LBM.rho[i, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self.LBM.rho[i, j] + self.LBM.rho[i + 1, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self.LBM.rho[i, j] + self.LBM.rho[i - 1, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self.LBM.rho[i, j] + self.LBM.rho[i, ti.max(j - 1, 0)]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self.LBM.rho[i, j] + self.LBM.rho[i, ti.min(j + 1, self.LBM.nz - 1)]',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self.LBM.rho[i, jm]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self.LBM.rho[i, jp]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self.LBM.rho[im, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self.LBM.rho[ip, j]', 'rho:lattice'),
    # EOS / equilibrium-speed site: the lattice book is chosen here before the
    # second-order term is applied (same rho:lattice label as the rest of _flow).
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'rho + rho0 * (3.0 * eu + (4.5 * eu * eu - 1.5 * uu) * scale)', 'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self.LBM.rho[i, j + 1] - self.LBM.rho[i, j - 1]', 'rho:lattice'),
    # _mom_rho: the thermal-pressure neighbour macro already frozen at t=0 (:107),
    # NOT the raw instantaneous rho field (the census below pins that swap).
    ('src/LBM/LBM_ax/_flow.py', 'rho', 'self._mom_rho(self.LBM.rho[nb_i, nb_j])',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_flow.py', 'rho',
     'self._mom_rho(self.LBM.rho[nb_i, nb_j]) * (1.0 - theta_nb)', 'rho:lattice'),
    ('src/LBM/LBM_ax/_io.py', 'rhos', 'rhos', 'rhos:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', '_rho_phys',
     'ti.max(lbm._rho_phys(i, j), EPS)', 'rho_phys'),
    ('src/LBM/LBM_ax/_step_sources.py', '_rho_phys',
     'ti.max(lbm._rho_phys(i, j), EPS)', 'rho_phys'),
    # P2 arm (task-6, books.md §6.2): thermalPropertiesFluid.capacityDensity:
    # physical -- the shared fluid_capacity helper's cp_f*_rho_phys branch
    # (sits next to the archived cp_f*rho_lattice branch further down).
    ('src/LBM/LBM_ax/_step_sources.py', '_rho_phys',
     'ti.max(lbm._rho_phys(i, j), lbm.tol)', 'rho_phys'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho',
     'cp_f * ti.max(lbm.rho[i, j], EPS)', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho',
     'phi_here20 / ti.max(rho, EPS) + S_nb / ti.max(self.LBM.rho[im, j], EPS)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho - self.LBM.rho[im, j]',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho',
     'self.LBM.rho[i + 1, j] - self.LBM.rho[i - 1, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho',
     'self.LBM.rho[i, j + 1] - self.LBM.rho[i, j - 1]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'ti.max(lbm.rho[i, j], EPS)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'ti.max(lbm.rho[i, j], EPS)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'ti.max(lbm.rho[i, j], EPS)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'ti.max(lbm.rho[i, j], EPS)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'ti.max(lbm.rho[i, j], lbm.tol)',
     'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos', 'rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos', 'rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos', 'rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos',
     'solid_capacity_model(self.LBM, TS_phys, i, j) * rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos',
     'solid_capacity_model(self.LBM, TS_phys, i, j) * rhos', 'capacity:instant'),
    # P1 arm (task-6, books.md §6.2): thermalPropertiesSolid.diffusivityDensity:
    # instantaneous -- the DERIVED solid diffusivity denominator divided by the
    # same rhos(t) book the three solid sources use (the archived default is the
    # frozen rhos_ref site below).
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos',
     'ti.max(lbm.rhos[i, j], EPS)', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos_ref',
     'ti.max(lbm.rhos_ref[i, j], EPS)', 'rhos_ref:frozen'),
    ('src/LBM/common/_thermal_base.py', 'rho',
     'tf.conductivity(i) / tf.LBM.rho[i] / tf.capacity_m(i)', 'rho:lattice'),
    ('src/LBM/common/_thermal_base.py', 'rho',
     'ti.max(tf.LBM.rho[i], tf.LBM.tol)', 'rho:lattice'),
    ('src/LBM/common/_thermal_base.py', 'rhos', 'ti.max(ts.LBM.rhos[i], ts.LBM.tol)',
     'capacity:instant'),
    # Derivation of the solid diffusivity divides by the FROZEN seed table, not by
    # the instantaneous rhos(t) book (100e9fa7, "冻结表观分母"): same choice the
    # archived conduction leg below (a strict xfail) records -- the three solid
    # sources still divide by rhos(t).
    ('src/LBM/common/_thermal_base.py', 'rhos_ref',
     'ts.conductivity(i) / ti.max(ts.LBM.rhos_ref[i], ts.LBM.tol) / ts.capacity_m(i)',
     'rhos_ref:frozen'),
    ('src/LBM/common/_thermal_base.py', 'rhos_ref',
     'ti.max(ts.LBM.rhos_ref[i], ts.LBM.tol)', 'rhos_ref:frozen'),
    # ── 2026-12-08 登记：合并后的 ax 既有代码增长（逐条读源码确认是既有账的读取，
    #    不是新账）。books.md 的勘误小节同步。
    ('src/LBM/LBM_ax/_solid_fv_ax.py', 'rhos', 'rhos', 'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[0, 0]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[0, 0]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[0, 0]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[0, nz - 1]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[i, 0]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[i, 0]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[i, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[i, nz - 1]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'lbm.rho[i, nz - 1]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho * self.LBM.w5[2]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho * self.LBM.w5[2]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho * self.LBM.w5[4]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'rho * self.LBM.w5[4]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rho', 'self.LBM.rho[i, j]', 'rho:lattice'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos',
     'solid_capacity_model(lbm, Ts, is_, js) * ti.max(lbm.rhos[is_, js], lbm.tol)',
     'capacity:instant'),
    ('src/LBM/LBM_ax/_step_sources.py', 'rhos',
     'ti.max(lbm.rhos[is_, js], lbm.tol)', 'capacity:instant'),
    ('src/LBM/common/_thermal_base.py', '_rho_phys',
     'eucken_conductivity(tf, i) / ti.max(tf.LBM._rho_phys(i), EPS) / tf.capacity_m(i)',
     'rho_phys'),
    ('src/LBM/common/_thermal_base.py', '_rho_phys',
     'tf.conductivity(i) / ti.max(tf.LBM._rho_phys(i), EPS) / tf.capacity_m(i)',
     'rho_phys'),
    ('src/LBM/common/_thermal_base.py', '_rho_phys',
     'ti.max(tf.LBM._rho_phys(i), tf.LBM.tol)', 'rho_phys'),
    ('src/LBM/common/_thermal_base.py', 'rhos',
     'ts.conductivity(i) / ti.max(ts.LBM.rhos[i], ts.LBM.tol) / ts.capacity_m(i)',
     'capacity:instant'),
)

_BOOK_TOKENS = ("rhos_ref", "rhos", "_rho_phys", "rho")
_SCANNED = sorted(str(p.relative_to(ROOT)).replace("\\", "/")
                  for p in (ROOT / "src/LBM/LBM_ax").glob("*.py"))
_SCANNED.append("src/LBM/common/_thermal_base.py")


def _names(node):
    out = set()
    for n in ast.walk(node):
        if isinstance(n, ast.Name):
            out.add(n.id)
        elif isinstance(n, ast.Attribute):
            out.add(n.attr)
        elif isinstance(n, ast.Call):
            f = n.func
            out.add(f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", ""))
    return out


def _book_label(rel, token, snippet):
    """把站点归到五本账之一；与 BOOK_SITES 的第四列同构。"""
    if token == "rhos_ref":
        return "rhos_ref:frozen"
    if token == "_rho_phys":
        return "rho_phys"
    if token == "rho":
        return "rho_phys:definition" if rel.endswith("_core.py") else "rho:lattice"
    if rel.endswith("_io.py"):
        return "rhos:instant"
    return "capacity:instant"


def _scan_book_sites():
    rows = []
    for rel in _SCANNED:
        tree = ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not (isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)):
                continue
            for side in (node.left, node.right):
                hits = [t for t in _BOOK_TOKENS if t in _names(side)]
                if not hits:
                    continue
                token = ("rhos_ref" if "rhos_ref" in hits else
                         "rhos" if "rhos" in hits else
                         "_rho_phys" if "_rho_phys" in hits else "rho")
                snippet = ast.unparse(side)
                rows.append((rel, token, snippet, _book_label(rel, token, snippet)))
    return rows


def test_g1_the_density_book_sites_are_exactly_the_allowlist():
    """G1：新增/删除一个乘 rho/rhos/rhos_ref/_rho_phys 的站点都必须来改这张表。"""
    actual = _scan_book_sites()
    # 非空腿：扫到 0 个站点等于门没牙（R62）。
    assert len(actual) > 40, (
        f"the scanner found only {len(actual)} sites -- it is not reading the "
        f"audited files anymore; scanned: {len(_SCANNED)} files")
    def key(row):
        return (row[0], row[1], row[2])

    got = sorted(actual, key=key)
    want = sorted(BOOK_SITES, key=key)
    added = [r for r in got if r not in want]
    removed = [r for r in want if r not in got]
    assert not added and not removed, (
        "the density-book site census moved.\n"
        f"  NEW sites (add to BOOK_SITES + books.md): {added}\n"
        f"  GONE sites (remove from BOOK_SITES + books.md): {removed}\n"
        "A new site means a new place where the gas/solid book is chosen -- that "
        "must be a deliberate decision recorded in docs/audit/"
        "ax_reaudit_2026-10-23/books.md, not a drive-by edit.")


def test_g1_the_book_census_is_pinned():
    """账目普查：每本账的站点数与 books.md 的表一致（标签被改也会报红）。"""
    actual = _scan_book_sites()
    counts = {}
    for row in actual:
        counts[row[3]] = counts.get(row[3], 0) + 1
    assert counts == {
        "rho:lattice": 63,
        "capacity:instant": 13,
        "rho_phys": 6,
        "rho_phys:definition": 1,
        "rhos:instant": 1,
        "rhos_ref:frozen": 3,
    }, f"book census moved: {counts}"


# ─────────────────────────── 夹具 ───────────────────────────

def _solver(*, gas=True, p0=P0, r_spec=R_GAS, t_ref=305.0,
            trange=(T_REF, T_REF + T_SCALE), solid=0.0, rhos=0.0,
            radiation=False):
    """ax + AB + BGK 的最小热-化学求解器（单进程内多次构造是允许的）。"""
    s = LBM2DAxialSolver(
        Lx=float(NR - 1), Ly=float(NZ), nz=NZ, dx=1.0, dt=1.0,
        isThermal=True, isChemical=True, isRadiation=radiation,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
        single_buffer_aa=False,
    )
    s.eos = 1
    s.bc = [BC_FLOW.axis, BC_FLOW.wall, BC_FLOW.wall, BC_FLOW.wall]
    s.set_BCs(s.bc)
    s.set_fluid_Trange(list(trange))
    s.set_solid_Trange(list(trange))
    s.set_specie("wood", True, 18.0, is_solid=True)
    s.set_specie("N2", False, 28.0)
    s.set_inert_specie("N2")
    for f in range(4):
        s.set_specie_BC("N2", f, BC.zeroGradient)
    s.rho.fill(1.0)
    s.v.fill(0.0)
    s.v_raw.fill(0.0)
    s.sp_FIX_S[0].fill(1.0)
    s.sp_S[0].fill(1.0)
    if gas:
        s.set_gas_state(p0, r_spec, t_ref)
    s.init_simulation()
    s.set_time_lattice(1.0)          # step() 否则会重跑 t=0 的 IC 分支
    s.solid.from_numpy(np.full((NR, NZ), float(solid), dtype=np.float32))
    s.rhos.fill(float(rhos))
    return s


@ti.kernel
def _probe_rho_phys(s: ti.template(), out: ti.template()):
    for i, j in out:
        out[i, j] = s._rho_phys(i, j)


def _rho_phys_of(s):
    out = ti.field(float, shape=(NR, NZ))
    _probe_rho_phys(s, out)
    ti.sync()
    return out.to_numpy()


# ─────────────────────── G2: 两本气相账的关系 ───────────────────────

def test_g2_rho_phys_is_the_lattice_density_times_the_gas_state_factor():
    """G2 主腿：均匀 T、无反应 ⇒ 逐格 `_rho_phys/rho_lat == P0/(R·T)`。

    这条把「两本账之间只有一个标量因子」钉死，并把 305/736/879 K 的三个比值
    作为 T 扫描的基准打印出来（books.md §2.2 的读数就是这里产的）。
    """
    s = _solver()
    s.rho.fill(1.2345)       # 非 1，证明是比例而非恒等
    ratios = {}
    for T in (305.0, 736.0, 879.0):
        s_val = np.float32((T - T_REF) / T_SCALE)
        s.TF_S.fill(float(s_val))
        # 真正被 kernel 用到的 T（f32 归一化后的物理温度）
        t_act = float(s.TF_v_ref) + float(s_val) * float(s.TF_v_scale)
        want = P0 / (R_GAS * t_act)
        rho_phys = _rho_phys_of(s)
        rho_lat = s.rho.to_numpy()
        got = rho_phys / rho_lat
        rel = np.abs(got - want) / want
        assert rel.max() < 1e-5, (
            f"T={T} K: rho_phys/rho_lat must be P0/(R T)={want:.6f}, got "
            f"{got.min():.6f}..{got.max():.6f} (max rel {rel.max():.2e})")
        assert rel.max() < 1e-5
        ratios[T] = (float(got.mean()), float(want), float(rel.max()))
    print("\nG2 ratio table  T[K]  rho_phys/rho_lat=factor  1/factor")
    for T, (got, want, rel) in ratios.items():
        print(f"  {T:6.0f} K   {got:.6f} (want {want:.6f}, rel {rel:.1e})"
              f"   {1.0 / got:.4f}")
    # 736 K 是最有判别力的腿：因子 < 0.5 ⇒ 两本账差 > 2 倍
    assert ratios[736.0][0] < 0.5


def test_g2_reference_state_the_two_books_coincide():
    """G2 基准腿：参考态 `P0/(R·T) == 1` ⇒ `_rho_phys` 与 `rho_lat` 逐位重合。

    这是 T 扫描的零点：把 T 从这里挪开时，**唯一**允许变化的量就是因子
    `P0/(R·T)`；任何额外因子（历史 `(rho_lat-1)` 项、p_abs/R/T 换算、pore 因子）
    都会让这条腿变红。用 p0=287, R=1, T=287 让因子在 f32 里精确等于 1.0。
    """
    s = _solver(gas=True, p0=287.0, r_spec=1.0, t_ref=287.0,
                trange=(287.0, 288.0))
    s.TF_S.fill(0.0)         # T = 287 K 均匀，因子恒 1
    s.rho.fill(3.5)
    rho_phys = _rho_phys_of(s)
    rho_lat = s.rho.to_numpy()
    rel = np.abs(rho_phys - rho_lat) / np.abs(rho_lat)
    print(f"\nG2 reference state: max rel |rho_phys - rho_lat| = {rel.max():.3e}")
    assert rel.max() < 1e-12, (
        f"at the reference state the two books must coincide bit-for-bit, got "
        f"max rel {rel.max():.3e} (rho_phys {rho_phys[0, 0]}, rho_lat "
        f"{rho_lat[0, 0]})")


def test_g2_without_a_gas_state_rho_phys_is_the_identity():
    """未声明 gasState 的归档腿：`_rho_phys` 必须逐位等于 rho_lat（lam=1 的同款）。"""
    s = _solver(gas=False)
    s.rho.fill(0.99743)
    rho_phys = _rho_phys_of(s)
    assert np.array_equal(rho_phys, s.rho.to_numpy()), (
        "without gasState the physical density book must not exist at all")


# ───────────────────── G3: 三处容量分母 ─────────────────────

def _fill_streams(s, tf_frac, ts_frac, ts_s=None):
    """按 `step_ab_macro_scalar` 的恢复口径填分布层：T_lat = ΣG/r。

    `ts_s` 同时写进 TS_S，因为反应热分母经 `_effective_solid_cp` 读 **TS_S**，
    而换热/辐射读的是 G_comp 恢复出来的 Ts —— 两者必须一致，否则比较的就不是
    同一个温度（这个坑本身就是 books.md §3.4 的一条）。
    """
    for q in range(5):
        s.TF_G_comp[q].fill(float(tf_frac))
        s.TS_G_comp[q].fill(float(ts_frac))
    r = float(s.r_field[CELL[0]])
    ts_lat = 5.0 * float(ts_frac) / r
    if ts_s is None:
        ts_s = ts_lat
    s.TS_S[CELL[0], CELL[1]] = float(ts_s)
    return ts_lat


@ti.kernel
def _probe_capacity(s: ti.template(), out: ti.template(), T: ti.f32,
                    i: ti.i32, j: ti.i32):
    out[None] = fluid_capacity(s, T, i, j)


@ti.kernel
def _probe_reaction_heat(rx: ti.template(), lb: ti.template(), dH: ti.f32,
                         i: ti.i32, j: ti.i32):
    lb.TS_dS[i, j] = 0.0
    rx._route_reaction_heat(dH, 0.0, i, j)


@ti.kernel
def _probe_radiation(sc: ti.template(), lb: ti.template(), out: ti.template(),
                     i: ti.i32, j: ti.i32):
    Ts = lb.TS_v_ref + lb.TS_S[i, j] * lb.TS_v_scale
    out[None] = (sc._emissivity_local(i, j, Ts)
                 * 5.67e-8 * lb.TS_radiation_surface[i, j] / lb.dx
                 * quartic_exchange(Ts, lb.TS_Tambient[None]))


_BOOKS = None


def _books_solver():
    """G3 单例：radiation 武装、solid=0.6、rhos=630、rhos_ref=1000。

    只编译一次 `step_ab_macro_scalar`（`ti.static(radiation ...)` 编译期定死），
    三处容量都从这一个实例反解：先测反应热（清零后直接调真 ti.func），再测换热
    （radiation_surface=0 把辐射项抹掉），最后测辐射（Tf=Ts 让交换 dH≡0）。
    """
    global _BOOKS
    if _BOOKS is not None:
        return _BOOKS
    s = _solver(solid=0.6, rhos=630.0, radiation=True)
    s.TS_isRadiation = True
    s.TS_emissivity.fill(0.54)
    s.TS_radiation_surface.fill(0.0)
    s.TS_Tambient[None] = 1200.0
    s.rhos_ref.fill(1000.0)          # ≠ rhos：让 capacityReference 契约可判别
    s.TS_exchangeCoef.fill(2.0)
    s.TS_exchangeSurface.fill(1.0)
    s._p_capacity_ref = False
    _BOOKS = s
    return s


def _measure_reaction(s):
    """反应热处的 C：真 `_route_reaction_heat`，dH=1 ⇒ TS_dS = -1/(C·TS_v_scale)。"""
    i, j = CELL
    _probe_reaction_heat(s.reactions, s, 1.0, i, j)
    ti.sync()
    ts_dS = float(s.TS_dS[i, j])
    assert ts_dS != 0.0, "the reaction-heat site produced no source"
    return -1.0 / (ts_dS * float(s.TS_v_scale))


def _measure_exchange(s):
    """换热处的 C：真宏 kernel，TS_dS=dH/(C·TS_v_scale)、TF_dS=-dH/(C_f·TF_v_scale)。"""
    i, j = CELL
    ts_lat = _fill_streams(s, tf_frac=0.5, ts_frac=0.1)
    s.TS_radiation_surface.fill(0.0)      # 抹掉辐射项，TS_dS 只剩交换
    s.scalar.step_ab_macro_scalar()
    ti.sync()
    ts_phys = float(s.TS_v_ref) + float(ts_lat) * float(s.TS_v_scale)
    cap = ti.field(float, shape=())
    _probe_capacity(s, cap, ts_phys, i, j)
    ti.sync()
    c_f = float(cap[None])
    tf_dS, ts_dS = float(s.TF_dS[i, j]), float(s.TS_dS[i, j])
    assert tf_dS != 0.0 and ts_dS != 0.0, "the exchange site produced no source"
    return (-tf_dS * c_f * float(s.TF_v_scale)
            / (ts_dS * float(s.TS_v_scale)))


def _measure_radiation(s):
    """辐射处的 C：真宏 kernel 在 Tf==Ts（交换 dH≡0）下只剩辐射项。"""
    i, j = CELL
    _fill_streams(s, tf_frac=0.1, ts_frac=0.1)
    s.TS_radiation_surface.fill(1.0)
    s.scalar.step_ab_macro_scalar()
    ti.sync()
    ts_dS = float(s.TS_dS[i, j])
    assert ts_dS != 0.0, "the radiation site produced no source"
    rad_t = ti.field(float, shape=())
    _probe_radiation(s.scalar, s, rad_t, i, j)
    ti.sync()
    return (float(rad_t[None]) * float(s.dt)
            / (ts_dS * float(s.TS_v_scale)))


def test_g3_the_three_solid_source_sites_share_one_capacity():
    """G3：换热 / 反应热 / 辐射三处的 C = cp(T_s, Y)·rhos 必须相等。

    读数全部从真 kernel 反解（不是复写表达式）：反应热 C 由真
    `_route_reaction_heat`（dH=1）反解；换热 C 由真 `step_ab_macro_scalar` 的
    TF_dS/TS_dS 反解（radiation_surface=0 抹掉辐射项）；辐射 C 由同一 kernel 在
    Tf==Ts（交换 dH≡0）时反解。
    """
    s = _books_solver()
    c_rxn = _measure_reaction(s)
    c_exch = _measure_exchange(s)
    c_rad = _measure_radiation(s)
    ts_lat = 5.0 * 0.1 / float(s.r_field[CELL[0]])       # Tf==0.1+0.1 ⇒ Ts 同值
    ts_phys = float(s.TS_v_ref) + ts_lat * float(s.TS_v_scale)
    print("\nG3  capacity book at T_s=%.2f K, rhos=630, rhos_ref=1000"
          % ts_phys)
    print("  exchange   C = %.6e" % c_exch)
    print("  reaction   C = %.6e" % c_rxn)
    print("  radiation  C = %.6e" % c_rad)
    print("  ratios: exch/rxn = %.9f  rad/rxn = %.9f"
          % (c_exch / c_rxn, c_rad / c_rxn))
    assert c_exch == pytest.approx(c_rxn, rel=1e-5), (
        "the gas-solid exchange and the reaction heat must divide by the same "
        "C = cp_s(T_s)*rhos; they do not")
    assert c_rad == pytest.approx(c_rxn, rel=1e-5), (
        "the radiation site must divide by the same C = cp_s(T_s)*rhos; it does "
        "not")


def test_g3_capacity_reference_is_inert_on_the_ax_sources():
    """现状登记（不是契约）：`capacityReference: true` 对 ax 三条源项是 no-op。

    `_p_capacity_ref` 在全仓只有一个读者：`common/_thermal_base.py:165,171` 的
    `volumetric_heat_capacity_solid`（2D/3D 路径）。ax 的三处分母
    （`_step_sources.py:2129-2138`、`:2151-2154`、`_chemical.py:605-609`）直接读
    瞬时 `rhos`，从不看这个开关 ⇒ 打开它不会有任何数值变化。
    """
    s = _books_solver()
    c_off = _measure_reaction(s)
    s._p_capacity_ref = True
    c_on = _measure_reaction(s)
    s._p_capacity_ref = False
    print("\nG3 capacityReference: C_rxn(off) = %.6e  C_rxn(on) = %.6e"
          % (c_off, c_on))
    assert c_on == pytest.approx(c_off, rel=1e-6), (
        "capacityReference moved the ax reaction-heat capacity -- if this fires "
        "the switch was wired on ax: update books.md and flip the xfail below")


@pytest.mark.xfail(strict=True, reason=(
    "契约未实现：capacityReference: true 应当只把反应热的归一化换成冻结的 "
    "rhos_ref（loader 的日志文案如此声明），但 ax 从不读这个开关 ⇒ 反应热仍用"
    "瞬时 rhos。实施后本条转绿，须移除 xfail 标记。"))
def test_g3_capacity_reference_should_move_the_reaction_heat_denominator():
    """契约腿：armed 时反应热分母必须是 cp·rhos_ref（冻结），而不是 cp·rhos。"""
    s = _books_solver()
    cp = _measure_reaction(s) / 630.0     # C = cp * rhos ⇒ 反解 cp
    s._p_capacity_ref = True
    c_on = _measure_reaction(s)
    s._p_capacity_ref = False
    want = cp * 1000.0                    # 契约：rhos_ref
    assert c_on == pytest.approx(want, rel=1e-6), (
        f"reaction heat still normalised by the instantaneous rhos "
        f"({c_on:.6e}) instead of rhos_ref ({want:.6e})")


@pytest.mark.xfail(strict=True, reason=(
    "四站点不同账：固相导热扩散率用冻结 rhos_ref（_step_sources.py:686），"
    "而三条体积热源用瞬时 rhos。736 K 腿末态 rhos_ref/rhos = 630/129.2 = 4.88，"
    "即同一张固相 T 方程里存在两个相差 4.88 倍的容量。统一后本条转绿。"))
def test_g3_conduction_capacity_is_the_same_book_as_the_sources():
    """契约腿：固相导热的分母必须与三条热源同一本容量账（瞬时 rhos）。"""
    src = (ROOT / "src/LBM/LBM_ax/_step_sources.py").read_text(encoding="utf-8")
    head = src.find("def _solid_diffusivity")
    assert head > 0, "no _solid_diffusivity"
    tail = src.find("\n    @ti.func", head)     # 函数体边界
    if tail < 0:
        tail = head + 8000
    window = src[head:tail]
    assert "def _solid_diffusivity" in window and len(window) > 1000, (
        "empty window: the source scan is not reading the function body")
    assert "rhos_ref" not in window, (
        "the solid conduction still divides by the frozen rhos_ref while the "
        "three source terms divide by the instantaneous rhos")

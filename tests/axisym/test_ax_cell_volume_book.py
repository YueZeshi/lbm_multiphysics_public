"""ax 环形单元体积账（2πr·dx²）与 r 加权站点的常驻门。

审计报告：````（）。

本门钉的是**记账口径**，不是物理精度：

* ``r`` 场是 cell-centred：``r_field[i] = (i + 0.5)·dx``，轴行 ``r = dx/2``
  永不为 0，所以 ``1/r`` 有限（轴行 ``1/r_lu = 2``）。
* 环体积元 ``2π·r·dx²`` 之和逐行等于解析圆柱体积
  ``π·(nr·dx)²·(nz·dx)``（不是笛卡尔 ``nr·nz·dx³``，两者差 ``π·nr/nz``）。
* 分布量存 ``G = r·f``、``H = r·φ``，宏观恢复除以 r；把存储或恢复的 r 拿掉
  都会让守恒量错一个 ``r``。
* 固体/交换面/辐射面都是 **per-total-volume** 的量（``solid = (1−ε)·occ``、
  ``exchangeSurface = SAV·occ``、``radiation_surface`` 存 ``S/V·dx``），
  在 r 加权流送里自动带体积，**不需要**再乘 r；band 支没有 solid 权重。
* 冻结量（``rhos_ref`` / ``coefDarcy`` / ``TS_radiation_surface`` /
  ``porosity`` / ``_p_rho_g_ref``）是**选择**，不是漏乘 r：本门登记它们的
  默认与放开旋钮，语料可达性单独一条腿。

牙口：``test_registry_has_teeth_under_single_token_deletion`` 对站点表逐条
做「删掉那个 r 记号」的种回验证——删了 r 的行在同一条正则下计数少一，证明
上面每一条登记都**因为** r 才被抓到，而不是因为周边文字恰好匹配。
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_AX = _REPO / "src" / "LBM" / "LBM_ax"
_COMMON = _REPO / "src" / "LBM" / "common"


def _text(rel: str) -> str:
    return (_REPO / rel).read_text(encoding="utf-8")


# ── L1/L2：r 场与环体积元（真求解器，不是 mock）─────────────────────


@pytest.fixture(scope="module")
def ax():
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    return LBM2DAxialSolver(
        Lx=7.0,
        Ly=8.0,
        nz=8,
        dx=1.0,
        dt=1.0,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
    )


def test_ring_radii_are_cell_centred_and_strictly_positive(ax):
    r = ax.r_field.to_numpy()
    expected = (np.arange(ax.nr) + 0.5) * ax.dx
    np.testing.assert_allclose(r, expected, rtol=0.0, atol=1e-6 * ax.dx)
    assert float(r.min()) > 0.0, "轴行 r=0 会让 1/r 发散"
    # 轴行就是 dx/2：几何项 1/(6 r_lu) = 1/3 是有限的最大值
    assert float(r[0]) == pytest.approx(0.5 * ax.dx, rel=1e-6)
    np.testing.assert_allclose(
        1.0 / (6.0 * r / ax.dx), (1.0 / 3.0) * (0.5 / (r / ax.dx)), rtol=1e-6
    )
    assert float((1.0 / (6.0 * r / ax.dx)).max()) == pytest.approx(1.0 / 3.0, rel=1e-6)


def test_ring_volume_integral_is_the_analytic_cylinder(ax):
    """Σ 2π·r·dx² = π·(nr·dx)²·(nz·dx)，逐层、逐子环都成立（1e-12）。"""
    r = ax.r_field.to_numpy()
    ring = 2.0 * np.pi * r * ax.dx**2  # (nr,)
    height = ax.nz * ax.dx
    total = float(np.sum(ring)) * ax.nz
    # r_field 是 f32 ⇒ 求和只能到 f32 相对精度（~1e-7）
    assert total == pytest.approx(np.pi * (ax.nr * ax.dx) ** 2 * height, rel=1e-5)
    for n in (1, 3, ax.nr):
        assert float(np.sum(ring[:n])) * ax.nz == pytest.approx(
            np.pi * (n * ax.dx) ** 2 * height, rel=1e-5
        )
    # 与笛卡尔体积口径的分离度：本夹具它们差 π·nr/nz 倍，弱到这个量级以下
    # 的夹具判不出「漏 r」，所以这里把分离度断死。
    cart = ax.nr * ax.nz * ax.dx**3
    # 解析比值：π(nr dx)²(nz dx)/(nr nz dx³) = π·nr（与 nz 无关）
    assert total / cart == pytest.approx(np.pi * ax.nr, rel=1e-5)
    assert total > 2.0 * cart, "夹具太弱：笛卡尔与环体积口径几乎相同"


# ── L3：存储 G=r·f、恢复 ρ=ΣG/r（真内核 init_kernel + ab_macro_from_G）──


def test_storage_carries_r_and_macro_recovery_divides_it_out(ax):
    nr, nz = ax.nr, ax.nz
    i = np.arange(nr)[:, None]
    j = np.arange(nz)[None, :]
    # 正的光滑密度场（不含固体，避免 solid 分支干扰）
    rho_in = (
        1.0
        + 0.20 * np.cos(2.0 * np.pi * (i + 0.5) / nr)
        * np.cos(2.0 * np.pi * (j + 0.5) / nz)
    ).astype(np.float32)
    ax.rho.from_numpy(rho_in)
    ax.init_kernel()

    r = ax.r_field.to_numpy()
    g = ax.G_comp.to_numpy()  # (nr, nz, 9)
    # Σ_k w9[k] = 1 ⇒ Σ_k G = r·rho：存储里必须带 r
    np.testing.assert_allclose(
        g.sum(axis=2), r[:, None] * rho_in, rtol=2e-6, atol=0.0
    )
    # 一步流送前的 raw 动量也是 r·rho·u0（此处 u0=0）
    e = np.array([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1],
                  [1, 1], [-1, 1], [-1, -1], [1, -1]], dtype=float)
    mr = np.einsum("k,ijk->ij", e[:, 0], g)
    mz = np.einsum("k,ijk->ij", e[:, 1], g)
    assert float(np.abs(mr).max()) < 1e-6 * float(np.abs(g).max())
    assert float(np.abs(mz).max()) < 1e-6 * float(np.abs(g).max())

    ax.flow.ab_macro_from_G()
    # ΣG/r 精确还原输入密度（f32 舍入级）；若恢复漏 /r，比值差一个 r
    np.testing.assert_allclose(ax.rho.to_numpy(), rho_in, rtol=2e-6, atol=0.0)


def test_axis_row_reconstruction_seed_is_bounded_not_singular(ax):
    """轴行 r=dx/2 的几何重构项是有限的 1/3，且被 +1/(6 r_lu) 抵消。

    这与 ``_macro_local`` 的实现一一对应：
        ur = (u0r + a/2 + 1/(6 r_lu))·r_lu/(r_lu + τ/3)
    在 ``u0 = a = 0`` 的种子里，i=0 行读到 ``1/(6·(0.5+ν))``；默认 ν=1/6
    （LU）⇒ 0.25 LU。生产路径的静止不动点是 ``u0r = −1/(6 r_lu)``
    （``init_flow_strict`` 的 ``G_comp = geq − 0.5·source`` 写出来的），
    所以真实静止态读回 0。本门只钉「有限且有界」，不要求种子为 0。
    """
    nr, nz = ax.nr, ax.nz
    ax.rho.from_numpy(np.ones((nr, nz), dtype=np.float32))
    ax.init_kernel()
    ax.flow.ab_macro_from_G()
    v = ax.v.to_numpy()
    seed = float(v[:, :, 0].max())
    assert np.isfinite(seed)
    assert 0.0 < seed <= 1.0 / 3.0 + 1e-6, f"轴行重构种子超出 1/3 上界: {seed}"
    assert seed == pytest.approx(0.25, rel=1e-4), "默认 ν=1/6 时轴行读回 0.25 LU"
    # 上界来源：1/(6 r_lu) ≤ 1/3，且 r_lu/(r_lu+τ/3) < 1
    r_lu = ax.r_field.to_numpy() / ax.dx
    assert float((1.0 / (6.0 * r_lu)).max()) == pytest.approx(1.0 / 3.0, rel=1e-6)


# ── L4/L5：固体/交换面/辐射面是 per-total-volume（真 solver + 真 setter）──


@pytest.fixture(scope="module")
def ax_thermal():
    from LBM.LBM_ax import LBM2DAxialSolver
    from LBM.util.flag import COLLISION_MODEL, STREAMING_MODEL

    return LBM2DAxialSolver(
        Lx=7.0,
        Ly=8.0,
        nz=8,
        dx=1.0,
        dt=1.0,
        streaming_model=STREAMING_MODEL.AB,
        collision_model=COLLISION_MODEL.BGK,
        isThermal=True,
        isPoro=True,
    )


def _sphere_mask(nr, nz, dx, radius, center_z):
    r = (np.arange(nr) + 0.5) * dx
    z = (np.arange(nz) + 0.5) * dx
    return (
        (r[:, None] ** 2 + (z[None, :] - center_z) ** 2) <= radius**2
    ).astype(np.float32)


def test_porous_solid_books_are_per_total_volume(ax_thermal):
    """``solid = (1−ε)·occ``、``rhos = ρ_s·occ``、``SAV_field = SAV·occ``。

    体积换算只走环体积元：``Σ 2πr dx²·SAV_field = SAV·V_masked``（精确），
    而 ``V_masked`` 与解析球体积只差阶梯化误差；若把环体积换成笛卡尔
    ``dx³``，同一和式会差 π·nr/nz 倍（本夹具 >2×，分离度断死）。
    """
    s = ax_thermal
    nr, nz, dx = s.nr, s.nz, s.dx
    # R=4dx（26 格）：阶梯化后 Σ环体积比解析球小 5.5%（R=2.5dx 时 8 格、差 23%
    # —— 那是离散化误差不是口径错，所以夹具用 15% 容差只作口径哨兵）
    radius, z_c = 4.0 * dx, 0.5 * nz * dx
    mask = _sphere_mask(nr, nz, dx, radius, z_c)
    occ = mask  # 整格 mask：_occupancy_fraction 原样返回
    sav, rhos0, eps = 1.0e5, 630.0, 0.4
    s.set_porous_solid(mask, porosity=eps, rhos=rhos0,
                       exchange_surface=sav, exchange_coef=2.0)

    solid = s.solid.to_numpy()
    rhos = s.rhos.to_numpy()
    sav_field = s.TS.exchangeSurface.to_numpy()
    np.testing.assert_allclose(solid, (1.0 - eps) * occ, rtol=0, atol=1e-7)
    np.testing.assert_allclose(rhos, rhos0 * occ, rtol=0, atol=1e-4)
    np.testing.assert_allclose(sav_field, sav * occ, rtol=0, atol=1e-3)

    ring = 2.0 * np.pi * s.r_field.to_numpy() * dx**2  # (nr,)
    v_masked = float(np.sum(ring[:, None] * occ))
    # 交换面：per-total-volume 的 SAV 乘环体积 ⇒ 总交换面积 = SAV·V_masked
    assert float(np.sum(ring[:, None] * sav_field)) == pytest.approx(
        sav * v_masked, rel=1e-5
    )
    # 体积本身对解析球（阶梯化容差 15%）
    v_sphere = 4.0 / 3.0 * np.pi * radius**3
    assert v_masked == pytest.approx(v_sphere, rel=0.15)
    # 若换成笛卡尔体积元，同一 mask 的「体积」会小 π·nr/nz 倍（>2×）
    v_cart = float(np.sum(np.full((nr, nz), dx**3) * occ))
    assert v_masked > 2.0 * v_cart, "夹具太弱：两种体积口径接近"


def test_radiation_surface_is_stored_as_sv_times_dx(ax_thermal):
    """``radiation_surface`` 存 ``S/V·dx``（无量纲）；用点除 dx 还原 1/m。

    surface 支：``S/V = exchange_sv``（常量），故
    ``Σ (rad/dx)·2πr dx² = exchange_sv·V_mask`` —— 精确闭合；
    band 支：``S/V = a_s·exp(−a_s·dist·dx)``，**与 solid 无关**（没有
    ``occ``/``solid`` 权重）——这是当前契约，改它必须同时改本条与报告。
    """
    s = ax_thermal
    nr, nz, dx = s.nr, s.nz, s.dx
    ring = 2.0 * np.pi * s.r_field.to_numpy() * dx**2
    mask = _sphere_mask(nr, nz, dx, 2.5 * dx, 0.5 * nz * dx)

    # surface 支
    s.TS.radiation_surface.from_numpy(np.zeros((nr, nz), dtype=np.float32))
    sv = 1.0e5
    s.set_radiation_surface(mask, sv, emissivity=0.54)
    rad = s.TS.radiation_surface.to_numpy()
    np.testing.assert_allclose(rad, sv * mask * dx, rtol=1e-6, atol=1e-3)
    sv_phys = rad / dx
    assert float(np.sum(sv_phys * ring[:, None])) == pytest.approx(
        sv * float(np.sum(ring[:, None] * mask)), rel=1e-5
    )

    # band 支：与 solid 无关（契约登记）
    s.TS.radiation_surface.from_numpy(np.zeros((nr, nz), dtype=np.float32))
    a_s, dist = 3580.0, mask.copy()  # 每格到表面距离 = 1 格
    s.set_radiation_surface(mask, 0.0, emissivity=0.54,
                            absorption_coeff=a_s, distance=dist)
    band = s.TS.radiation_surface.to_numpy()
    expect = dx * a_s * np.exp(-a_s * dist * dx) * mask
    np.testing.assert_allclose(band, expect, rtol=1e-6, atol=1e-9)
    # 把 solid 改成一半，band 支的存储值不变（没有体积分数权重）
    s.solid.from_numpy(0.5 * s.solid.to_numpy())
    s.TS.radiation_surface.from_numpy(np.zeros((nr, nz), dtype=np.float32))
    s.set_radiation_surface(mask, 0.0, emissivity=0.54,
                            absorption_coeff=a_s, distance=dist)
    np.testing.assert_allclose(s.TS.radiation_surface.to_numpy(), band,
                               rtol=0, atol=1e-9)


def test_radiation_and_exchange_sources_are_per_total_volume():
    """源项除的是 ``cp·rhos(t)``（总环体积），没有 r、也没有 ε。

    这是「体积账」的读侧：r 只出现在标量碰撞的注入 ``H_collided[0] += r·dS``
    （``_step_sources.py`` 唯一站点，见 L6 登记），源本身是 per-volume。
    """
    src = _text("src/LBM/LBM_ax/_step_sources.py")
    assert "TS_radiation_surface[i, j]" in src
    assert re.search(r"TS_radiation_surface\[i, j\]\s*/\s*self\.LBM\.dx", src), \
        "辐射面必须除以 dx 还原 S/V"
    assert re.search(
        r"TS_dS\[i, j\] \+= \(?\s*\n?\s*.*rad.*dt", src, re.S
    ) or re.search(r"TS_dS\[i, j\] \+= \(", src), "辐射源写 TS_dS"
    # 源项除数是 cp_s(T)·rhos(t)（每总体积的固体热容），不是 cp·rhos_ref
    assert len(re.findall(r"\* rhos \* self\.LBM\.TS_v_scale", src)) >= 2, \
        "辐射/交换源必须除 cp_s(T)·rhos(t)（per total volume）"
    assert re.search(r"rhos = ti\.max\(self\.LBM\.rhos\[i, j\], self\.LBM\.tol\)", src)
    # 交换源只出现 h_sav = coef·SAV（per total volume），无 r
    assert re.search(
        r"h_sav = self\.LBM\.TS_exchangeCoef\[i, j\] \* self\.LBM\.TS_exchangeSurface\[i, j\]",
        src,
    )
    assert not re.search(r"h_sav\s*=\s*.*r_field", src), "交换源不得再乘 r"
    # 源项除数的分母里不许出现环半径（否则会变成 per-pore 或再乘一次体积）
    for m in re.finditer(r"dH / \(([^)]*)\)", src):
        assert "r_field" not in m.group(1), "交换源除数的分母里出现 r_field"


def test_species_and_scalar_books_recover_divide_by_r():
    """标量/物种的宏观恢复都是 ``φ = ΣH/r``（r 从存储里除掉）。"""
    chem = _text("src/LBM/LBM_ax/_chemical.py")
    assert re.search(
        r"return c \* \(1\.0 / ti\.static\(r_field\)\[i\]\) \* lam", chem
    ), "绝对浓度必须 Σg_comp/r"
    step = _text("src/LBM/LBM_ax/_step_sources.py")
    # 开口面补丁：早先的 `phi_nb *= 1.0 / r` 随那个分支折进标准路径而消失
    # （`_open_z_scalar_missing` 现在直接写 r·(平衡人口)，不再先恢复 φ 再乘回 r）。
    # 同一条不变量仍钉在：存进去的是 H = r·f，不是 f。
    assert re.search(r"val = r \* self\.LBM\.w5\[q_miss\] \* phi\b", step)
    assert re.search(r"phi_own \*= 1\.0 / r", step)
    assert re.search(r"Tf \*= 1\.0 / r", step)
    assert re.search(r"Ts \*= 1\.0 / r", step)


# ── L6：r 站点登记表（删一个 r 记号即红）────────────────────────────


# (相对路径, 正则, 期望计数, 种回时删掉的记号)
_R_WEIGHT_SITES: list[tuple[str, str, int, str]] = [
    # 分布存储 G = r·f
    ("src/LBM/LBM_ax/_core.py",
     r"self\.G_comp\[i, j\]\[k\] = r \* self\.w9\[k\] \* rho_i", 1, "r * "),
    ("src/LBM/LBM_ax/_core.py",
     r"self\.G_buffer\[i, j\]\[k\] = r \* self\.w9\[k\] \* rho_i", 1, "r * "),
    # 质量源注入 r·drho·w_k（AB 与 AA 各一处）
    ("src/LBM/LBM_ax/_flow.py",
     r"self\.LBM\.G_buffer\[i, j\]\[k\] \+= r \* drho_local \* w_k", 1, "r * "),
    ("src/LBM/LBM_ax/_evolution.py",
     r"self\.G_buffer\[i, j\]\[k\] \+= r \* drho_local \* w_k", 1, "r * "),
    # 标量源注入：唯一一处 r·dS（telescoping 求和 ΣH_out = ΣH_in + r·dS）
    ("src/LBM/LBM_ax/_step_sources.py",
     r"H_collided\[0\] \+= \(in_sum \+ r \* dS\) - col_sum", 1, "r * "),
    ("src/LBM/LBM_ax/_collision.py",
     r"H_out\[q\] \+= r \* invar \* dS_local", 1, "r * "),
    ("src/LBM/LBM_ax/_collision.py",
     r"g_std = H_local \* inv_r", 1, "inv_r"),
    # 宏观恢复 /r
    ("src/LBM/LBM_ax/_flow.py",
     r"rho = ti\.max\(sumG / r, EPS\)", 1, "/ r"),
    ("src/LBM/LBM_ax/_flow.py",
     r"rho_new = ti\.max\(Gsum / self\.LBM\.r_field\[i\], EPS\)", 2,
     "/ self.LBM.r_field[i]"),
    # 几何重构项
    ("src/LBM/LBM_ax/_flow.py", r"\+ 1\.0 / \(6\.0 \* r_lu\)", 1, "r_lu"),
    ("src/LBM/LBM_ax/_chemical.py",
     r"return c \* \(1\.0 / ti\.static\(r_field\)\[i\]\) \* lam", 1,
     "ti.static(r_field)[i]"),
    # 采样器：两个积分器 + 手算面通量 + 边界台账
    ("src/LBM/sampling.py",
     r'ring_vol = 2\.0 \* np\.pi \* s\["_ax_rings"\] \* s\["dx"\] \*\* 2', 1,
     '_ax_rings"] * '),
    ("src/LBM/sampling.py",
     r'ring = 2\.0 \* np\.pi \* float\(r_row\[i\]\) \* s\["dx"\] \*\* 2 / s\["dt"\]',
     1, "float(r_row[i]) * "),
    ("src/LBM/sampling.py",
     r'\(2\.0 \* np\.pi \* s\["_ax_rings"\] \* s\["dx"\] \*\* 2\)\[:, None\]', 1,
     '_ax_rings"] * '),
    # 几何：球/圆柱壳表面面积（app）与 PLIC 体积（GEO）
    ("src/LBM/app.py",
     r"cell_volume = 2\.0 \* np\.pi \* radii \* dx \* dx", 1, "* radii * "),
    ("src/LBM/app.py",
     r"cell_volume = 2\.0 \* np\.pi \* radius\[:, None\] \* dx\*\*2", 2,
     "* radius[:, None] * "),
    ("src/LBM/app.py",
     r"cell_volume = \(2\.0 \* np\.pi \* radius\[:, None\] \* dx \* dx\)", 1,
     "* radius[:, None] * "),
    # IBM：环加权合力与环力注入
    ("src/LBM/common/_ibm.py",
     r'total = 2\.0 \* np\.pi \* np\.einsum\("i,ijk->k", r_lu, f\)', 1,
     "np.einsum"),
    ("src/LBM/common/_ibm.py",
     r"ring = 2\.0 \* ti\.math\.pi / self\.dx", 1, "2.0 * "),
    ("src/LBM/common/_ibm.py",
     r"return self\.lbm\.r_field\.to_numpy\(\) / self\.dx", 1,
     "/ self.dx"),
]

_REGISTRY_FILES = sorted({p for p, *_ in _R_WEIGHT_SITES})


def test_r_weighting_station_registry():
    """每条 r 站点都必须**在**；少一条 = 有人把体积/半径因子删了。"""
    assert len(_REGISTRY_FILES) >= 8, "登记表覆盖面太小"
    total_bytes = sum(len(_text(p).encode("utf-8")) for p in _REGISTRY_FILES)
    assert total_bytes > 100_000, "读到的源码总量异常（路径/编码失效？）"
    problems = []
    for path, pattern, expected, _token in _R_WEIGHT_SITES:
        found = len(re.findall(pattern, _text(path)))
        if found != expected:
            problems.append(f"{path}: {pattern!r} -> {found} (期望 {expected})")
    assert not problems, "r 站点缺失/漂移:\n" + "\n".join(problems)


def test_registry_has_teeth_under_single_token_deletion():
    """种回验证：把某条命中的 r 记号删掉，同一条正则的计数必须少一。

    这证明每条登记都是被 **r 本身** 抓到的；否则删了 r 也照样绿，门就是纸的。
    """
    for path, pattern, expected, token in _R_WEIGHT_SITES:
        text = _text(path)
        matches = re.findall(pattern, text)
        assert len(matches) == expected
        hit = matches[0]
        assert token in hit, f"{path}: 种回记号 {token!r} 不在命中串 {hit!r} 里"
        mutated = text.replace(hit, hit.replace(token, "", 1), 1)
        after = len(re.findall(pattern, mutated))
        assert after == expected - 1, (
            f"{path}: 删掉 {token!r} 后计数仍是 {after}（期望 {expected - 1}）"
            f" —— 该条目不是靠 r 抓到的"
        )


# ── L6b：站点**普查**（新站点出现即红，必须来登记）──────────────────
#
# 上面的登记表只保证「已登记的站点还在」；这一条保证「没登记的站点
# 不会悄悄出现」。计数口径：r 记号 = r_field[ / r_lu / inv_r / _ax_rings
# 的出现次数；2π 记号 = np.pi / ti.math.pi / math.pi 的出现次数。
# 任何一条新增/删除都是**有意的记账变化**，必须同时更新本表与
#  的站点表。

_CENSUS_GLOBS = (
    "src/LBM/LBM_ax/*.py",
    "src/LBM/common/*.py",
    "src/LBM/sampling.py",
    "src/LBM/app.py",
    "src/LBM/GEO/*.py",
)
_R_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])(?:r_field\[|r_lu(?![A-Za-z0-9_])"
    r"|inv_r(?![A-Za-z0-9_])|_ax_rings(?![A-Za-z0-9_]))"
)
_TWO_PI_RE = re.compile(r"(?<![A-Za-z0-9_])(np\.pi|ti\.math\.pi|math\.pi)(?![A-Za-z0-9_])")

_CENSUS: dict[str, tuple[int, int]] = {
    "src/LBM/GEO/sdf.py": (0, 3),
    "src/LBM/LBM_ax/__init__.py": (2, 0),
    "src/LBM/LBM_ax/_collision.py": (2, 0),
    "src/LBM/LBM_ax/_core.py": (8, 0),
    "src/LBM/LBM_ax/_evolution.py": (1, 0),
    "src/LBM/LBM_ax/_flow.py": (105, 0),
    "src/LBM/LBM_ax/_io.py": (0, 1),
    "src/LBM/LBM_ax/_step_sources.py": (24, 0),
    # 固相有限体积导热（ax）新增文件：1 处径向几何读取。
    "src/LBM/LBM_ax/_solid_fv_ax.py": (1, 0),
    "src/LBM/common/_ibm.py": (4, 3),
    "src/LBM/sampling.py": (7, 4),
    "src/LBM/app.py": (0, 30),
    "src/LBM/GEO/_mesh_measures.py": (0, 2),
    "src/LBM/GEO/_plic.py": (0, 2),
    "src/LBM/GEO/_surface_area.py": (0, 4),
    "src/LBM/GEO/_volume_fraction.py": (0, 7),
}


def _census(files):
    seen: dict[str, tuple[int, int]] = {}
    for p in files:
        rel = p.relative_to(_REPO).as_posix()
        text = p.read_text(encoding="utf-8")
        n_r = len(_R_TOKEN_RE.findall(text))
        n_pi = len(_TWO_PI_RE.findall(text))
        if n_r or n_pi:
            seen[rel] = (n_r, n_pi)
    return seen


def test_r_weighting_census_requires_registration():
    """普查：新增 r / 2π 站点 ⇒ 本门红 ⇒ 必须登记到报告与 _CENSUS。"""
    files = sorted({p for g in _CENSUS_GLOBS for p in _REPO.glob(g)})
    assert len(files) >= 35, f"扫到的 ax 源文件太少: {len(files)}"
    total_bytes = sum(p.stat().st_size for p in files)
    assert total_bytes > 200_000, "读到的源码总量异常（glob/编码失效？）"

    seen = _census(files)
    problems = [
        f"{k}: 实测 {seen.get(k)} / 基线 {_CENSUS.get(k)}"
        for k in sorted(set(seen) | set(_CENSUS))
        if seen.get(k) != _CENSUS.get(k)
    ]
    assert not problems, (
        "r/2π 站点普查漂移（新站点必须先登记到 cell_volume.md 再改 _CENSUS）:\n"
        + "\n".join(problems)
    )
    # 分离度：r 记号与 2π 记号都不能是 0，否则「全等」是空命题。
    # 读数绑 02dcf562（2026-11-01）：147 / 55。前值 163 / 48 绑 2026-10-23 的审计树，
    # 之后 5c302959（注释/docstring 精简 51.7%）、c78bd802、44f0be9a、d369346e 与
    # `_slbm.py` 合并进 `__init__.py` 改了逐文件计数——普查对象是源码文本。
    # 2026-12-08：_solid_fv_ax.py 首次登记 + _step_sources/app 的新站点 ⇒ 153 / 56
    # （登记见 cell_volume.md 的勘误小节）。
    # 2026-12-09：AA 定向 z 面闭包（_aa_z_face_closure）新增 1 处 r 读取 ⇒ 154 / 56。
    assert sum(v[0] for v in seen.values()) == 154
    assert sum(v[1] for v in seen.values()) == 56


def test_census_detects_an_unregistered_station():
    """普查的牙：在真实源码文本里插一个新站点，检测器必须 +1。"""
    flow = _REPO / "src" / "LBM" / "LBM_ax" / "_flow.py"
    text = flow.read_text(encoding="utf-8")
    base = len(_R_TOKEN_RE.findall(text))
    assert base == _CENSUS["src/LBM/LBM_ax/_flow.py"][0]
    mutated = text + "\n# planted: x = self.LBM.r_field[i]\n"
    assert len(_R_TOKEN_RE.findall(mutated)) == base + 1, "检测器看不见新 r 站点"
    assert len(_R_TOKEN_RE.findall(mutated)) != base, "空命题：插桩前后计数相同"
    # 2π 侧同理
    assert len(_TWO_PI_RE.findall(text + "\ny = 2.0 * np.pi * r\n")) == (
        len(_TWO_PI_RE.findall(text)) + 1
    )


# ── L7：冻结量清单（默认值 + 放开旋钮 + 唯一写入点）──────────────────


def test_frozen_volume_books_and_their_release_knobs():
    """用户问的「该乘体积却被冻结」：逐条登记默认值与放开键（代码为准）。"""
    core = _text("src/LBM/LBM_ax/_core.py")
    io = _text("src/LBM/LBM_ax/_io.py")
    step = _text("src/LBM/LBM_ax/_step_sources.py")
    loader = _text("src/LBM/config/_config_loader.py")

    # (1) rhos_ref：t=0 快照 + checkpoint 恢复（2026-11-21 的 C-08 修复：
    #     归档 rhos_ref，旧档缺键时按恢复值冻结并告警）。不得有第四处。
    ref_sites = re.findall(r"rhos_ref\.from_numpy\(", io)
    assert len(ref_sites) == 3, \
        "rhos_ref 只允许 t=0 快照一次 + checkpoint 恢复两处（不得逐步骤改写）"
    assert "self.rhos_ref.from_numpy(self.rhos.to_numpy())" in io, "t=0 快照点不见了"
    assert 'ckpt["rhos_ref"]' in io, "checkpoint 恢复分支不见了"
    assert "diffusivityDensity" in loader and "instantaneous" in loader, \
        "固体扩散率的分母有放开键 thermalPropertiesSolid.diffusivityDensity"
    assert re.search(
        r"ti\.max\(lbm\.rhos_ref\[i, j\], EPS\)", step
    ), "默认分母 = 冻结的 rhos_ref"
    # (2) capacityReference：把反应热容量分母切到 t=0 的 rhos_ref
    assert "capacityReference" in loader and "_p_capacity_ref" in loader
    # (3) 气相热容是否乘孔隙体积。登记值（当前树 = True， 翻开）：
    #     HEAD 曾是 False（整格当气体、高估 1/eps）；报告 §4(a) 建议放开，
    #     工作树已按该建议改默认并保留 `fluidCapacityVolumetric: false` 的
    #     逐位回退。**默认再变时必须同步翻正这里与 cell_volume.md §3。**
    assert re.search(r"self\._fluid_capacity_volumetric = True", core), (
        "fluidCapacityVolumetric 默认已变：先登记到 cell_volume.md §3 再改本行"
    )
    assert "fluidCapacityVolumetric" in loader
    # 该开关必须是活的（消费点在标量容量里），否则「翻开」是空话
    step_src = _text("src/LBM/LBM_ax/_step_sources.py")
    assert re.search(r"ti\.static\(lbm\._fluid_capacity_volumetric\)", step_src)
    # (4) coefDarcy 存 dx² 单位（冻结的是换算，不是物理量）
    assert re.search(r"coefDarcy \*= self\.dx\*\*2", io), \
        "porousMedia.darcy → LU 要乘 dx²"
    assert re.search(r"coefForchheimer \* self\.dx", io), \
        "forchheimer 乘 dx 一次方"
    # (5) _p_rho_g_ref：sourceDensity: fixed 时的冻结参考密度
    assert re.search(r"lb\._p_rho_g_ref = ", loader)
    # (6) radiation_surface 只由 host setter 写，内核不写
    for ax_file in sorted(_AX.glob("*.py")):
        body = ax_file.read_text(encoding="utf-8")
        assert not re.search(r"radiation_surface\s*\[[^\]]*\]\s*=[^=]", body), (
            f"{ax_file.name} 在内核里写 radiation_surface —— 它只在 host setter 写"
        )
    assert re.search(r"radiation_surface\.from_numpy", _text(
        "src/LBM/common/_shared_io.py"))


def test_frozen_knobs_are_reachable_in_the_yaml_corpus():
    """语料活性腿：这些放开键确实被真配置用过（不是代码里的死开关）。"""
    from config_corpus import load, shipped_configs  # noqa: PLC0415

    paths = shipped_configs() + shipped_configs(subdir="benchmarks")
    assert len(paths) >= 500, f"语料读到的文件数异常: {len(paths)}"
    configs = [load(p) for p in paths]

    def walk(node, path, hits):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, (*path, str(k)), hits)
        elif isinstance(node, list):
            for v in node:
                walk(v, path, hits)
        elif path:
            hits.setdefault(".".join(path), []).append(node)

    hits: dict[str, list] = {}
    for cfg in configs:
        walk(cfg, (), hits)

    def count_leaf(name: str) -> int:
        """按叶子键名计数（不受层级位置影响）。"""
        return sum(len(v) for k, v in hits.items() if k.split(".")[-1] == name)

    ax_cfgs = sum(
        1
        for cfg in configs
        if cfg.get("basic", {}).get("dimension") == 2
        and cfg.get("basic", {}).get("axisym") is True
    )
    assert ax_cfgs >= 450, f"ax 配置数异常: {ax_cfgs}"
    # 活性腿：porosity 键满地都是，证明 walk 真的在解析 YAML
    assert count_leaf("porosity") > 100

    # 放开键：真配置用过（不是代码里的死开关）
    for key in ("diffusivityDensity", "fluidCapacityVolumetric",
                "fluidDiffusivityDensityBasis", "capacityReference",
                "sourceDensity"):
        assert count_leaf(key) >= 1, f"语料里没有任何配置使用 {key}"
    # 而「形态」键还没放开：只允许审计 A/B 腿（≤2）用到
    for key in ("porousEquilibriumSuperficial", "bodyForceFullWeight"):
        assert count_leaf(key) <= 2, (
            f"{key} 突然被大量配置使用 —— 先补 A/B 再放开"
        )

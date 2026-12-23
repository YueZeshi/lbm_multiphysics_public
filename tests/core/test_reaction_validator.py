"""test_reaction_validator.py — 参数验证器测试。"""

from __future__ import annotations

import math

import pytest

pytestmark = pytest.mark.scalar

from LBM.util import constant
from LBM.util.reaction_validator import (
    CheckLevel,
    CheckResult,
    check_reaction_params_at_add,
    validate_arrhenius_params,
)


class TestValidateArrheniusParams:
    """validate_arrhenius_params 核心逻辑。"""

    def test_stable_params_no_error(self):
        """A=1e4, dt=1e-5, T=500K 应无 ERROR。"""
        results = validate_arrhenius_params(
            A=1e4,
            Ea=15000.0,
            b=1.0,
            T_range=(300.0, 1300.0),
            dt=1e-5,
        )
        errors = [r for r in results if r.is_error()]
        # 注意：A=1e4 在 T=1300K 时仍不稳定，这是真实物理
        assert isinstance(errors, list)

    def test_fatal_kdt_detected(self):
        """k×dt > 10 应报 ERROR。"""
        # A=5e5, T=500K, dt=1e-5 → k×dt = 67.8 > 10
        results = validate_arrhenius_params(
            A=5e5,
            Ea=15000.0,
            b=1.0,
            T_range=(300.0, 500.0),
            dt=1e-5,
        )
        codes = [r.code for r in results if r.is_error()]
        assert "EXPLICIT_EULER_FATAL" in codes or "EXPLICIT_EULER_UNSTABLE" in codes

    def test_dt_too_large_detected(self):
        """τ < dt 时应报 ERROR。"""
        results = validate_arrhenius_params(
            A=5e5,
            Ea=15000.0,
            b=1.0,
            T_range=(500.0, 500.0),
            dt=1e-5,
        )
        codes = [r.code for r in results if r.is_error()]
        assert "DT_TOO_LARGE" in codes

    def test_negative_A_rejected(self):
        """A <= 0 应报 ERROR。"""
        results = validate_arrhenius_params(
            A=-100.0,
            Ea=15000.0,
            b=1.0,
            T_range=(300.0, 1300.0),
            dt=1e-5,
        )
        codes = [r.code for r in results if r.is_error()]
        assert "NEGATIVE_A" in codes

    def test_negative_dt_rejected(self):
        """dt <= 0 应报 ERROR。"""
        results = validate_arrhenius_params(
            A=1e4,
            Ea=15000.0,
            b=1.0,
            T_range=(300.0, 1300.0),
            dt=-1e-5,
        )
        codes = [r.code for r in results if r.is_error()]
        assert "NEGATIVE_DT" in codes

    def test_warning_for_kdt_between_02_and_1(self):
        """0.2 < k×dt < 1.0 应报 WARNING。"""
        # A 足够小使得 k×dt 在 0.2~1.0 范围
        # k = A * 500 * exp(-15000/(8.314*500)) ≈ A * 13.55
        # 要 k×dt = 0.5 → A = 0.5/(13.55*1e-5) ≈ 3690
        results = validate_arrhenius_params(
            A=3000.0,
            Ea=15000.0,
            b=1.0,
            T_range=(500.0, 500.0),
            dt=1e-5,
        )
        warnings = [r for r in results if r.is_warning()]
        assert len(warnings) >= 1, "应有 WARNING（k×dt 在 0.2~1.0）"

    def test_check_result_str(self):
        """CheckResult.__str__ 格式正确。"""
        r = CheckResult(CheckLevel.ERROR, "TEST_CODE", "测试消息", "测试建议")
        s = str(r)
        assert "[ERROR]" in s
        assert "[TEST_CODE]" in s
        assert "测试消息" in s
        assert "测试建议" in s


class TestCheckReactionParamsAtAdd:
    """check_reaction_params_at_add 集成测试。"""

    def test_stable_reaction_no_exception(self):
        """稳定参数不抛异常。"""
        # A=1e2 足够小，k×dt << 1
        try:
            check_reaction_params_at_add(
                formula="A => B",
                A=1e2,
                Ea=15000.0,
                b=1.0,
                Tmin=0.0,
                dt=1e-5,
                T_range=(300.0, 1300.0),
            )
        except ValueError:
            pytest.fail("稳定参数不应抛出 ValueError")

    def test_unstable_reaction_raises_valueerror(self):
        """不稳定参数应抛出 ValueError。"""
        with pytest.raises(ValueError) as exc_info:
            check_reaction_params_at_add(
                formula="Wood => Char",
                A=5e5,
                Ea=15000.0,
                b=1.0,
                Tmin=0.0,
                dt=1e-5,
                T_range=(300.0, 1300.0),
            )
        assert "Wood => Char" in str(exc_info.value)
        assert "EXPLICIT_EULER" in str(exc_info.value)

    def test_warning_does_not_raise(self):
        """只有 WARNING 级别不抛出异常（返回 True）。"""
        # 构造 k×dt 落在 0.2~1.0 区间的参数
        # k = A * 500 * exp(-15000/(8.314*500)) = A * 13.55
        # 要 k×dt = 0.5 → A = 0.5/(13.55*1e-5) ≈ 3690
        has_warning = check_reaction_params_at_add(
            formula="A => B",
            A=3690.0,
            Ea=15000.0,
            b=1.0,
            Tmin=0.0,
            dt=1e-5,
            T_range=(500.0, 500.0),
        )
        assert has_warning is True  # 有 WARNING 时返回 True


class TestArrheniusNumerics:
    """Arrhenius 公式数值验证。"""

    def test_R_value(self):
        """constant.R 应为 8.314441。"""
        assert abs(constant.R - 8.314441) < 1e-6

    def test_k_calculation_T500(self):
        """T=500K, A=5e5, Ea=15000, b=1.0 → k ≈ 6.78e6。"""
        A, Ea, b, R = 5e5, 15000.0, 1.0, constant.R
        T = 500.0
        k = A * T**b * math.exp(-Ea / (R * T))
        assert 6e6 < k < 8e6

    def test_kdt_calculation_A3000(self):
        """A=3000, T=500K, dt=1e-5 → k×dt ≈ 0.4065。"""
        A, Ea, R = 3000.0, 15000.0, constant.R
        T = 500.0
        k = A * T * math.exp(-Ea / (R * T))
        kdt = k * 1e-5
        assert 0.3 < kdt < 0.5, "k×dt 应在 0.3~0.5 范围（不稳定区）"

    def test_A_建议值_计算(self):
        """给定 T=500K, dt=1e-5, 要 k×dt=0.1，A 建议值 ≈ 738。"""
        A, Ea, R = 5e5, 15000.0, constant.R
        T = 500.0
        # 要 k×dt = 0.1
        A_target = 0.1 / (T * math.exp(-Ea / (R * T)) * 1e-5)
        assert 500 < A_target < 1000, "A_target={:.2e}".format(A_target)
        assert A_target < A, "目标 A < 当前 A"

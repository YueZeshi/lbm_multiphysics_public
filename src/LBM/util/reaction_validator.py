"""reaction_validator.py — 反应动力学参数校验。

``add_reaction`` 时查 Arrhenius 参数与显式 Euler 稳定性（k·dt 阈值：> 1.0 或 > 10 = ERROR，
> 0.2 = WARNING）。
"""

import math
import warnings
from dataclasses import dataclass
from enum import Enum

from LBM.util import constant


class CheckLevel(Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


@dataclass
class CheckResult:
    level: CheckLevel
    code: str
    message: str
    suggestion: str = ""

    def is_error(self) -> bool:
        return self.level == CheckLevel.ERROR

    def is_warning(self) -> bool:
        return self.level == CheckLevel.WARNING

    def __str__(self) -> str:
        prefix = f"[{self.level.value}]"
        msg = f"{prefix} [{self.code}] {self.message}"
        if self.suggestion:
            msg += f"\n         Suggestion: {self.suggestion}"
        return msg


# 1. Static parameter validation (called during add_reaction)


def validate_arrhenius_params(
    A: float,
    Ea: float,
    b: float,
    T_range: tuple[float, float],
    dt: float,
    solid_content: float = 0.5,
) -> list[CheckResult]:
    """查 Arrhenius 参数是否合理，返回 list[CheckResult]（ERROR 在前）。

    A 单位 1/s（b>0 时含温度量纲），Ea 单位 J/mol，T_range 单位 K，dt 单位 s；
    solid_content 是典型固相体积分数，影响实际反应浓度。
    """
    results: list[CheckResult] = []
    R = constant.R  # 8.314441 J/(mol·K)

    if A <= 0:
        results.append(
            CheckResult(
                CheckLevel.ERROR,
                "NEGATIVE_A",
                "Frequency factor A={:.2e} must be positive".format(A),
                "Set A to a positive value, e.g., A=1e3 ~ 1e6",
            )
        )

    if Ea < 0:
        results.append(
            CheckResult(
                CheckLevel.ERROR,
                "NEGATIVE_EA",
                "Activation energy Ea={:.2e} J/mol cannot be negative".format(Ea),
                "Activation energy Ea >= 0",
            )
        )

    if b < 0:
        results.append(
            CheckResult(
                CheckLevel.WARNING,
                "NEGATIVE_B",
                "Temperature exponent b={:.2f} is negative, making reaction rate higher at low temperatures".format(
                    b
                ),
                "Typically b ∈ [0, 2], recommend b >= 0",
            )
        )

    if dt <= 0:
        results.append(
            CheckResult(
                CheckLevel.ERROR,
                "NEGATIVE_DT",
                "Time step dt={:.2e} must be positive".format(dt),
                "Set dt > 0, e.g., dt=1e-5",
            )
        )

    T_min, T_max = T_range
    for T_label, T in [("Min", T_min), ("Max", T_max)]:
        if T <= 0:
            continue
        k = A * T**b * math.exp(-Ea / (R * T))
        kdt_max = k * dt  # First-order reaction (reactant concentration ~1)

        if kdt_max > 10.0:
            results.append(
                CheckResult(
                    CheckLevel.ERROR,
                    "EXPLICIT_EULER_FATAL",
                    "At T={:.0f}K max k×dt={:.1f}, explicit Euler completely unusable".format(
                        T, kdt_max
                    ),
                    "Reduce dt to < {:.2e}s, or decrease A".format(1.0 / k),
                )
            )
        elif kdt_max > 1.0:
            results.append(
                CheckResult(
                    CheckLevel.ERROR,
                    "EXPLICIT_EULER_UNSTABLE",
                    "At T={:.0f}K k×dt={:.2f}, explicit Euler unstable (requires <1.0)".format(
                        T, kdt_max
                    ),
                    "Reduce dt to < {:.2e}s, or reduce A from {:.2e} to {:.2e}".format(
                        1.0 / k, A, min(A, 1.0 / (dt * T**b * math.exp(-Ea / (R * T))))
                    ),
                )
            )
        elif kdt_max > 0.2:
            results.append(
                CheckResult(
                    CheckLevel.WARNING,
                    "EXPLICIT_EULER_WARNING",
                    "At T={:.0f}K k×dt={:.3f} (>0.2), accuracy may be insufficient".format(
                        T, kdt_max
                    ),
                    "For accuracy, recommend k×dt < 0.2: reduce dt to < {:.2e}s".format(0.2 / k),
                )
            )

    T_char = (T_min + T_max) / 2.0 if T_min > 0 else T_max
    if T_char > 0:
        k_char = A * T_char**b * math.exp(-Ea / (R * T_char))
        if k_char > 0:
            tau = 1.0 / k_char  # s
            if tau < dt:
                results.append(
                    CheckResult(
                        CheckLevel.ERROR,
                        "DT_TOO_LARGE",
                        "Characteristic reaction time τ=1/k={:.2e}s < dt={:.2e}s, time step too large".format(
                            tau, dt
                        ),
                        "Reduce dt to < {:.2e}s (recommend dt ≈ τ/20 = {:.2e}s)".format(
                            tau, tau / 20
                        ),
                    )
                )
            elif tau < dt * 100:
                results.append(
                    CheckResult(
                        CheckLevel.WARNING,
                        "DT_LARGE",
                        "Characteristic reaction time τ={:.2e}s is only {:.0f}x larger than dt={:.2e}s".format(
                            tau, dt, tau / dt
                        ),
                        "Recommend dt ≈ τ/20 = {:.2e}s to capture the reaction process".format(
                            tau / 20
                        ),
                    )
                )

    if T_min > 0:
        if T_min < T_range[0]:
            results.append(
                CheckResult(
                    CheckLevel.WARNING,
                    "TMIN_BELOW_RANGE",
                    "Trigger temperature Tmin={:.0f}K is below simulation temperature range [{:.0f}, {:.0f}]K".format(
                        T_min, T_range[0], T_range[1]
                    ),
                    "Tmin should be set within the simulation temperature range",
                )
            )
        if Ea > 0:
            k_at_Tmin = A * T_min**b * math.exp(-Ea / (R * T_min))
            if k_at_Tmin < 1e-10:
                results.append(
                    CheckResult(
                        CheckLevel.INFO,
                        "TMIN_LOW_RATE",
                        "At Tmin={:.0f}K k={:.2e} 1/s, reaction barely activates".format(
                            T_min, k_at_Tmin
                        ),
                        "This is normal behavior (low temperature suppresses reaction). To react at low temperatures, lower Tmin or Ea",
                    )
                )

    return results


def check_reaction_params_at_add(
    formula: str,
    A: float,
    Ea: float,
    b: float,
    Tmin: float,
    dt: float,
    T_range: tuple[float, float] = (300.0, 1300.0),
    solid_content: float = 0.5,
) -> bool:
    """在 add_reaction() 里调用的便捷包装：打印 WARNING/ERROR，有 ERROR 即 ValueError。

    返回是否存在 WARNING（不影响运行）。
    """
    results = validate_arrhenius_params(A, Ea, b, T_range, dt, solid_content)
    results.sort(key=lambda r: (0 if r.is_error() else 1, 0 if r.is_warning() else 1))

    has_warning = False
    for r in results:
        if r.is_warning():
            warnings.warn(str(r))
            has_warning = True
        elif r.is_error():
            print("[LBM Validator] {}".format(r))

    errors = [r for r in results if r.is_error()]
    if errors:
        error_msgs = "\n".join("  - {}".format(r) for r in errors)
        raise ValueError(
            "[LBM] Reaction parameter validation failed, cannot add reaction '{}':\n{}\n"
            "Please fix the above ERROR-level parameters and retry.".format(formula, error_msgs)
        )

    return has_warning

"""gasState 能力门：不支持的源项口径必须响亮拒绝，不能静默退化。

2D Cartesian 的 ``pyro_lattice_increment`` 只有 ``sourceDensity: local`` 一支；
3D/ax 才有 ``fixed``/``reference``，``speciesSourceBook: flow`` 只在 ax 有消费者。
旧 loader 会把这些键收下再悄悄走 local/legacy，本门把它们钉成 ValueError。
"""
import logging

import pytest

from LBM.config._config_loader import _load_gas_state


class _NoArms:
    def __init__(self):
        self.gas_state = None

    def set_gas_state(self, p0, r_spec, t_ref=None):
        self.gas_state = (p0, r_spec, t_ref)


class _CapableArms:
    def __init__(self):
        self.gas_state = None
        self._p_source_density_ref = False
        self._p_source_density_fixed = False
        self._p_species_source_book_flow = False

    def set_gas_state(self, p0, r_spec, t_ref=None):
        self.gas_state = (p0, r_spec, t_ref)


@pytest.fixture
def logger():
    return logging.getLogger("test_gas_state_capability_gate")


def _config(**gas_extra):
    gas = {
        "referencePressure": 1.0e5,
        "specificGasConstant": 296.8,
    }
    gas.update(gas_extra)
    return {"flowProperties": {"gasState": gas}}


def test_fixed_source_density_is_rejected_without_the_kernel_arm(logger):
    with pytest.raises(ValueError, match="fixed.*not implemented on _NoArms"):
        _load_gas_state(_config(sourceDensity="fixed", sourceTRef=305.0), _NoArms(), logger)


def test_reference_source_density_is_rejected_without_the_kernel_arm(logger):
    with pytest.raises(ValueError, match="reference.*not implemented on _NoArms"):
        _load_gas_state(_config(sourceDensity="reference"), _NoArms(), logger)


def test_source_tref_without_fixed_is_rejected(logger):
    with pytest.raises(ValueError, match="sourceTRef is only legal with"):
        _load_gas_state(
            _config(sourceDensity="local", sourceTRef=305.0), _CapableArms(), logger
        )


def test_explicit_legacy_book_is_rejected(logger):
    with pytest.raises(ValueError, match="explicit 'legacy' is retired"):
        _load_gas_state(_config(speciesSourceBook="legacy"), _CapableArms(), logger)


def test_flow_book_is_rejected_without_its_ax_flag(logger):
    with pytest.raises(ValueError, match="flow is implemented.*axisymmetric format only"):
        _load_gas_state(_config(speciesSourceBook="flow"), _NoArms(), logger)


def test_capable_solver_keeps_fixed_book_and_flow_book(logger):
    lb = _CapableArms()
    _load_gas_state(
        _config(sourceDensity="fixed", sourceTRef=305.0, speciesSourceBook="flow"),
        lb,
        logger,
    )
    assert lb.gas_state == (1.0e5, 296.8, None)
    assert lb._p_source_density_fixed is True
    assert lb._p_source_density_ref is False
    assert lb._p_species_source_book_flow is True


def test_omitted_book_and_local_density_are_the_archived_no_op(logger):
    lb = _CapableArms()
    _load_gas_state(_config(sourceDensity="local"), lb, logger)
    assert lb._p_source_density_fixed is False
    assert lb._p_source_density_ref is False
    assert lb._p_species_source_book_flow is False

"""PascalCase alias compatibility — LBM_ax thermal accessors .

History: the P1''' naming migration kept a full set of PascalCase
aliases (Boundary_condition_*, GetTF/GetTS, Arrehnius typos) pinned by this
test. Those had zero callers outside this file and were fully removed in (TODO resolution), so their entries are gone.

What remains here — and why: ``AxialLBMBase.TF``/``.TS`` and
``_ScalarFieldProxy.Tambient`` are still ACTIVELY used by tests and scripts
(``s.TF.get_normalized_value(...)``, ``s.TS.Tambient[None] = ...``), so they
stay as supported accessors until callers migrate to ``.tf``/``.ts``/``.ambient``.
"""

import pytest

from LBM.LBM_ax._core import AxialLBMBase, _ScalarFieldProxy

# (class, old_name, new_name) — alias must exist and be the new attribute.
ALIASES = [
    # LBM_ax cross-format accessors (actively used — kept deliberately)
    (AxialLBMBase, "TF", "tf"),
    (AxialLBMBase, "TS", "ts"),
    (_ScalarFieldProxy, "Tambient", "ambient"),
]


class TestPascalCaseAliases:
    """Every retained PascalCase alias resolves to the snake_case property."""

    @pytest.mark.parametrize(
        "cls,old_name,new_name",
        ALIASES,
        ids=[f"{c.__name__}.{o}" for c, o, _ in ALIASES],
    )
    def test_alias_points_to_snake_case(self, cls, old_name, new_name):
        assert hasattr(cls, old_name), f"{cls.__name__} lost deprecated alias {old_name}"
        assert hasattr(cls, new_name), f"{cls.__name__} missing snake_case {new_name}"
        assert getattr(cls, old_name) is getattr(cls, new_name), (
            f"{cls.__name__}.{old_name} should alias {new_name}"
        )

    def test_removed_aliases_stay_removed(self):
        """The TODO resolution removed the unused alias families;
        pin a representative sample so they are not accidentally revived."""
        from LBM.common._reaction_base import Reaction
        from LBM.LBM2D._core import LBM2DBase
        from LBM.LBM3D._core import LBM3DBase

        assert not hasattr(LBM2DBase, "GetTF")
        assert not hasattr(LBM3DBase, "Boundary_condition_NEE")
        assert not hasattr(Reaction, "Arrehnius")

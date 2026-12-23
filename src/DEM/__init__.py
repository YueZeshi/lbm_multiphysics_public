"""DEM — discrete-element granular sub-system.

Role:
    Public surface of the granular package: the ``DEMSystem`` state container,
    the ``DemConfig`` parser of the ``demModel`` block, and the two couplers
    that either stand alone (``NullCoupler``) or bind to an LBM solver
    (``LbmCoupler``).
Callers:
    LBM.config._dem_loader, LBM.run.runner, DEM.__main__, tests/dem/_api
"""

from DEM._config import DemConfig, initial_particles, parse_dem_model
from DEM._core import DEMSystem
from DEM._couple import LbmCoupler, NullCoupler

__all__ = [
    "DEMSystem",
    "DemConfig",
    "LbmCoupler",
    "NullCoupler",
    "initial_particles",
    "parse_dem_model",
]

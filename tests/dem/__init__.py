"""Validation gates for the DEM granular sub-system (``DEM``).

The package is self-contained: oracles, metrics, the single API adapter and
the gate bodies can all be executed before ``DEM`` lands (the physics
gates report SKIP, the oracle/metric/static gates stay live).
"""

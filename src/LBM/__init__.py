"""
LBM solver package — Lattice Boltzmann Method for reactive flow simulation.

Package structure:
- LBM2D/ — 2D D2Q9/D2Q5 solver (flow, scalar, thermal, chemistry)
- LBM3D/ — 3D D3Q19/D3Q7 solver (flow, scalar, thermal, chemistry)
- LBM_ax/ — Axisymmetric D2Q9 solver
- common/ — Shared base classes & mixins (_eq, _ibm, _reaction_base, _scalar_base,
  _shared_io, _snode, _specie_base, _thermal_base)
- config/ — Config loading/validation + programmatic case factory
- util/ — Enums, constants, unit conversion
- GEO/ — STL geometry tools
- run/ — Simulation runner (verify/production/restart)
- app.py — YAML orchestration
"""

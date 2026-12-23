# LBM Simulation Tutorials

Interactive Jupyter notebooks for learning Lattice Boltzmann Method simulations.

## Quick Start Guide

1. **01_quickstart.ipynb** - Complete beginner tutorial
   - Environment setup with uv
   - Generating YAML configurations programmatically
   - Physics principles (Re, Ma, dimensionless numbers)
   - Running simulations via Python API
   - Basic analysis & visualization
   - Advanced configurations (thermal, porous media)

2. **02_visualization.ipynb** - Post-processing masterclass
   - Loading checkpoint data
   - Extracting velocity fields
   - Temperature visualization (thermal cases)
   - Species concentration (multi-species)
   - Time series analysis
   - VTK file handling
   - Performance metrics calculation

## Prerequisites

- Python 3.12 (the exact pin lives in `pyproject.toml` under `requires-python`)
- Jupyter Notebook or Jupyter Lab installed
- `uv` package manager for dependencies

## Installation

```bash
# Create the venv and install dependencies — single entry point
make setup

# Activate it
source .venv/bin/activate  # Linux/Mac
# or
.venv\Scripts\activate  # Windows
```

## Usage

### Run Notebooks Locally

```bash
# Start Jupyter server
jupyter notebook docs/tutorials/

# Or use Jupyter Lab (preferred)
jupyter lab docs/tutorials/
```

Then open any `.ipynb` file in your browser.

### Verify Tutorial Execution

All notebooks include executable cells that can be run sequentially:

```python
# Test that imports work
import sys
sys.path.insert(0, 'src')

from LBM.config._case_factory import build_case
from LBM.app import run_case

# Generate sample config
cfg = build_case(dim=2, nx=100, ny=50, dx=1e-3, dt=1e-3, viscosity=1e-6)
print("Configuration generated successfully!")
```

## Next Steps

After completing tutorials:

1. Read [`velocity_profile.md`](../config/velocity_profile.md) for detailed inlet configuration
2. Study [`YAML_best_practices.md`](../config/YAML_best_practices.md) for comprehensive guidelines
3. Explore template system via [`scripts/templates.py`](../../scripts/templates.py)
4. Check additional examples in [`examples/`](../../examples/) directory

## Contributing

When adding new tutorials:

1. Follow the existing notebook structure
2. Include executable code cells (not just markdown)
3. Add validation checks at key steps
4. Include error troubleshooting section
5. Update this README with new content descriptions
6. Ensure all relative paths work from project root

---

Maintenance notes (version pins, run instructions) live with the code and
`CONTRIBUTING.md`, not in this page — this README describes the notebooks, not a snapshot
of the tree.

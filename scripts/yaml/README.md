# LBM Pyrolysis YAML Schema Reference

Comprehensive YAML configuration schema for the lattice Boltzmann biomass pyrolysis solver.

## Top-Level Sections

| Section | Required | Description |
|---------|----------|-------------|
| `basic` | **Yes** | Dimension, architecture, name, streaming & collision models |
| `spaceControl` | **Yes** | Domain physical size & grid spacing |
| `timeControl` | **Yes** | Timestep (DT) and end time |
| `module` | **Yes** | Physics module toggles |
| `flowProperties` | **Yes** | Fluid properties, EOS, body force |
| `boundaryCondition` | **Yes** | Per-face flow, thermal & species BCs |
| `initialCondition` | **Yes** | Initial fields (flow, thermal, chemical) |
| `outputControl` | **Yes** | Log/VTK/snapshot/checkpoint intervals |
| `geometry` | No | Particle/solid zone definitions |
| `thermalPropertiesFluid` | No* | Fluid thermal diffusivity, conductivity, capacity |
| `thermalPropertiesSolid` | No* | Solid thermal diffusivity, conductivity, capacity |
| `chemicalProperties` | No* | Species definitions, reactions, inert species |
| `radiationProperties` | No | Radiation model configuration |
| `debugSetting` | No | Debug check interval |
| `sampling` | No | Point/global/integral sampling config |
| `particleModel` | No | Sub-grid particle model config |

*Required when the corresponding `module` toggle is `true`.

## Section Detail

### 1. `basic` — Fundamental solver settings

```yaml
basic:
  dimension: 2            # 2 or 3
  arch: cpu               # cpu | gpu | cuda | vulkan
  name: case_name         # Simulation name (used for output directory, logging)
  streaming: ab          # ab | aa | slbm
  collision: bgk          # bgk | mrt  (default: bgk)
  solver_type: lbm        # lbm | slbm  (default: lbm, CLI override: --solver slbm)
```

`collision` selects BGK (single relaxation time) or MRT (multi-relaxation-time).
`solver_type` selects between standard LBM and SLBM (simplified LBM without distribution functions).

### 2. `spaceControl` — Domain geometry

```yaml
spaceControl:
  geometry: [0.04, 0.02, 0.0002]   # [X, Y, Z] in meters (physical domain size)
  DX: 2e-4                          # Grid spacing in meters
```

Number of cells = geometry[i] / DX for each dimension. For 2D, Z should be `DX` (single cell layer).

### 3. `timeControl` — Temporal discretisation & duration

```yaml
timeControl:
  DT: 5e-5                    # Timestep in seconds
  endTime: 2.5                # Total simulation time in seconds (physical)
  startTime: 0.0              # Start time offset in seconds (default: 0.0)
```

`endTime` may alternatively be specified as `steps: 50000` (lattice steps); if both are present `endTime` takes precedence.

### 4. `module` — Physics module toggles

```yaml
module:
  temperature: true        # Enable scalar temperature transport (D2Q5)
  chemistry: true          # Enable chemical species & reactions
  porous_media: false      # Enable porous media resistance model
  radiation: false         # Enable thermal radiation model
```

### 5. `flowProperties` — Fluid mechanics parameters

```yaml
flowProperties:
  eos: compressible            # compressible | incompressible | vanderwaals
  viscosity:
    type: constant             # constant | sutherland | mixture
    value: 3e-5                # kinematic viscosity in m²/s (constant type)
    # sutherland parameters:
    # As: 1e-6
    # Ts: 70
  bodyForce:                   # Body force vector (drives Poiseuille flow)
    x: 6.125e-6
    y: 0.0
    z: 0.0
```

The body force is applied via the Guo force-term scheme. The `< 1 - ω/2 >` attenuation factor must be accounted for in the YAML value (see step1 script for derivation).

### 6. `thermalPropertiesFluid` — Fluid thermal properties

```yaml
thermalPropertiesFluid:
  normalize:
    Trange: [200, 1200]      # Temperature normalisation range [T_min, T_max] in K
  thermalDiff:
    type: constant             # constant | Prandtl | derived
    value: 3e-5                # Thermal diffusivity in m²/s
    # Prandtl type:
    # Pr: 0.71
  conductivity:
    type: constant             # constant | polynomial | mixture
    value: 0.0258              # Thermal conductivity in W/m·K
  capacity:
    type: constant             # constant | polynomial | NASA7 | mixture
    value: 1000.0              # Specific heat capacity in J/kg·K
  delay: 0.0                   # Steps before thermal conductivity activates
```

### 7. `thermalPropertiesSolid` — Solid thermal properties

```yaml
thermalPropertiesSolid:
  normalize:
    Trange: [200, 1200]
  thermalDiff:
    type: constant
    value: 3e-5
  conductivity:
    type: constant
    value: 0.3
  capacity:
    type: constant
    value: 1500.0
  delay: 0.0
  shapeFactor: 1.0             # Cylinder→sphere conduction correction (LBM2D only)
```

### 8. `geometry` — Solid/particle zone geometry

```yaml
geometry:
  particle:                    # Arbitrary zone name (referenced in IC/BC)
    type: cylinder             # circle(2D)→cylinder | cylinder | box/rectangle | sphere | cone | stl
    center: [0.02, 0.01, 0]   # Centre in physical coords (m)
    radius: 0.004              # Radius (m) — for cylinder/sphere/cone
    height: 0.0002             # Height (m) — for cylinder/cone
    axis: [0, 0, 1]            # Cylinder/cone axis direction
  # box type:
  #   type: box
  #   center: [0.02, 0.01, 0]
  #   size: [0.008, 0.008, 0.0002]
```

Shape types `circle` (2D) and `rectangle` (2D) are aliased to `cylinder` and `box` respectively.

### 9. `chemicalProperties` — Species & reactions

```yaml
chemicalProperties:
  type: input                  # input | cantera
  delay: 0                     # Steps before chemistry activates
  clipSource: true             # Clip BGK reactions to prevent negative species
  inertSpecie: N2              # Optional inert carrier species name
  species:
    Wood:
      type: solid              # solid (Fix=True) or fluid (Fix=False)
      molemass: 100.0          # Molar mass (g/mol)
      composition: {C: 6, H: 10, O: 5}  # Elemental composition (optional)
      # Species-level properties (optional):
      viscosity:
        type: constant
        value: 1e-5
      diffusitivity:           # Note: misspelled in codebase but functional
        type: constant
        value: 1e-5
      thermodynamic:
        type: constant
        unit: mole-based       # mole-based | mass-based
        capacity: 0.0
        enthalpy: 0.0
      conductivity:
        type: constant
        value: 0.0258
    ...
  reactions:
    - name: primary            # Optional name
      equation: "Wood => 0.3 Char + 0.5 Tar + 0.2 Gas"
      rate-constant:
        A: 5e5                 # Pre-exponential factor (s⁻¹)
        Ea: 75000              # Activation energy (J/mol)
        b: 1.0                 # Temperature exponent
      unit: mole-based         # mole-based | mass-based
      kinetics: mole-based     # mole-based | mass-based
      deltaH: 200000           # Reaction enthalpy (J/mol, endothermic > 0)
```

Species `type: solid` → `Fix=True` (no advection, stays in particle zone).  
Species `type: fluid` → `Fix=False` (advected/diffused by flow).

### 10. `boundaryCondition` — Boundary conditions per face

Faces (2D): `left` (i=0), `right` (i=1), `down`/south (i=2), `up`/north (i=3).
Faces (3D): adds `forward` (i=4), `back` (i=5).

```yaml
boundaryCondition:
  left:
    flow: {type: periodic}     # periodic | wall | inlet | outlet/outlet_pressure |
                                # inlet_flowrate | outlet_convective | symmetric
    # thermalFluid: {type: periodic}
    # thermalSolid: {type: periodic}
  down:
    flow: {type: wall}
    thermalFluid: {type: fixedValue, value: 800}
    thermalSolid: {type: fixedValue, value: 800}
  up:
    flow: {type: wall}
    thermalFluid: {type: fixedValue, value: 800}
    thermalSolid: {type: fixedValue, value: 800}
```

**Scalar BC types:** `periodic`, `fixedValue`, `zeroGradient`, `ramp`, `none`.

**Inlet flow BC parameters:**
```yaml
flow:
  type: inlet
  velocity: [0.1, 0, 0]        # Required for inlet
  rho: 1.0                      # Optional density (default: 1.0)
```

**Outlet flow BC parameters:**
```yaml
flow:
  type: outlet                  # or outlet_pressure
  rho: 1.0                      # Optional (default: 1.0)
```

**Flowrate inlet:**
```yaml
flow:
  type: inlet_flowrate
  flowrate: 0.01                # Required
  rho: 1.0
```

**Convective outlet:**
```yaml
flow:
  type: outlet_convective
  uconv: 0.1                    # Optional convective velocity
  rho: 1.0
```

**Chemical species BC per face:**
```yaml
down:
  chemical:
    type: noSlip                # noSlip | fixedValue | zeroGradient | periodic
    # For fixedValue, per-species values:
    # N2: 1.0
```

**Ramped scalar BC (temperature ramp):**
```yaml
thermalFluid:
  type: ramp
  start: 300                    # Initial value
  rate: 1.0                     # Rate (K/s by default)
  unit: K/s                     # K/s or K/min
  end: 1200                     # Clamp value
```

### 11. `initialCondition` — Initial field values

```yaml
initialCondition:
  flow:
    rho: 1.0                    # Initial density
    velocity: [0, 0, 0]         # Initial velocity [vx, vy, vz]
  thermal:
    T: 300                      # Uniform initial temperature (K), sets both TF & TS
    # Or separate:
    # TF: 300
    # TS: 300
  chemical:
    Wood:
      zone: particle            # Zone name from geometry section, or "ALL"
      value: 1.0                # Initial mass fraction / concentration
    Char:
      zone: ALL
      value: 0.0
    Tar:
      zone: ALL
      value: 0.0
    Gas:
      zone: ALL
      value: 0.0
  solid:                        # Only for porous_media=true
    mySolid:
      type: poro                # poro | concrete | substract
      zone: ALL
      porosity: 0.4
      rho: 2000
      ...                       # Additional porous media parameters
```

### 12. `outputControl` — Output intervals & paths

```yaml
outputControl:
  log:
    interval: 0.5               # Log print interval in seconds (physical time)
  vtk:
    interval: 0                 # VTK export interval (0 = disabled)
    path: output                # Output directory
    clear: false                # Clear output directory before run
  snapshot:
    interval: 0                 # Snapshot export interval (0 = disabled)
    path: snapshot
  checkpoint:
    enabled: false              # Enable checkpoint restart files
    interval: 50                # Checkpoint interval in seconds (physical time)
    path: checkpoint            # Checkpoint directory
```

### 13. `debugSetting` — Debug options

```yaml
debugSetting:
  interval: 10                  # Python-level debug check interval (steps)
```

### 14. `sampling` — CSV-based field sampling

```yaml
sampling:
  output_dir: output/sampling
  interval: 1.0                 # Default sampling interval in seconds
  clear: false                  # Clear sampling directory before run
  items:
    - type: point
      field: TF.S
      location: [0.02, 0.01]   # Physical coordinates [x, y] in m
    - type: global_integral
      field: Wood.S
    - type: outlet_flux
      field: Tar.S
    - type: inlet_flux
      field: Gas.S
    - type: source_integral
      field: Wood.S
```

### 15. `radiationProperties` — Radiation model

```yaml
radiationProperties:
  type: mean_temp               # mean_temp | ramp
  Tambient: 300                 # Ambient temperature (K) — for mean_temp type
  # Ramp type:
  # type: ramp
  # start: 300
  # rate: 1.0
  # unit: K/s
  # end: 2000
  absorptionCoeff: 0            # Volumetric absorption coefficient
```

### 16. `particleModel` — Sub-grid particle model

```yaml
particleModel:
  dp: 0.002                    # Particle diameter (m)
  n_nodes: 20                  # Number of nodes per particle
  K0: 1e-12                    # Initial permeability (m²)
  K_char: 1e-10                # Char permeability (m²)
  h_conv: 100.0                # Convective heat transfer coefficient
```

## Default Values Summary

| Parameter | Default | Notes |
|-----------|---------|-------|
| `basic.arch` | `cpu` | |
| `basic.streaming` | `ab` (cpu) / `aa` (cuda) | Auto-selected |
| `basic.collision` | `bgk` | |
| `basic.solver_type` | `lbm` | |
| `flowProperties.eos` | `compressible` | `_config_loader.load_flow_properties` (YAML default since); legacy `ideal_gas` / `weakly_compressible` still load with a one-time warning |
| `timeControl.startTime` | `0.0` | |
| `boundaryCondition.*.flow.rho` | `1.0` (outlet) | |
| `radiationProperties.Tambient` | `300` | |
| `chemicalProperties.delay` | `0` | |
| `thermalProperties*.delay` | `0` | |
| `thermalPropertiesSolid.shapeFactor` | `1.0` | LBM2D only (scales solid conduction); 3D/LBM_ax raise `NotImplementedError` |
| `debugSetting.interval` | `10` | |
| `sampling.interval` | `1.0` | |
| `sampling.output_dir` | `output/sampling` | |
| `outputControl.checkpoint.enabled` | `false` | |
| `outputControl.checkpoint.interval` | `50` | Physical seconds |

## Minimal Working Config

```yaml
basic:
  dimension: 2
  arch: cpu
  name: minimal_test
  streaming: ab
  collision: bgk
spaceControl:
  geometry: [0.04, 0.02, 0.0002]
  DX: 2e-4
timeControl:
  DT: 5e-5
  endTime: 0.5
module:
  temperature: false
  chemistry: false
  porous_media: false
  radiation: false
flowProperties:
  eos: incompressible
  viscosity:
    type: constant
    value: 3e-5
boundaryCondition:
  left: {flow: {type: periodic}}
  right: {flow: {type: periodic}}
  down: {flow: {type: wall}}
  up: {flow: {type: wall}}
initialCondition:
  flow: {rho: 1.0, velocity: [0, 0, 0]}
outputControl:
  log: {interval: 0.5}
  vtk: {interval: 0}
  snapshot: {interval: 0}
  checkpoint: {enabled: false}
```

# Units & Scaling Guide — SI 单位与尺度变换指南

**Version**: v1.0   
**Status**: ✅ **COMPLETE** - Core framework implemented | Advanced topics ⏳ Optional expansion  
**Related**: [`velocity_profile.md`](../config/velocity_profile.md), [`YAML_best_practices.md`](../config/YAML_best_practices.md)

---

## 📖 Overview — 概述

This guide provides **dimensionless scaling rules** for converting physical quantities (SI units) to LBM lattice units, with specific focus on maintaining **Reynolds number (Re) invariance**.

本文档提供**无量纲缩放规则**，用于将物理量（SI 单位）转换为 LBM 格子单位，重点关注保持**雷诺数 (Re) 不变性**。

---

## 🔑 Key Principles — 核心原则

### Three Free Scales (三个自由尺度)

LBM requires exactly **three** independent scales to define a simulation:

| Scale | Symbol | SI Unit | Lattice Equivalent | Description |
|-------|--------|---------|-------------------|-------------|
| **Length** | `dx` | meters (m) | 1 lu (lattice unit) | Cell size |
| **Time** | `dt` | seconds (s) | 1 lu (lattice unit) | Time step |
| **Density** | `ρ₀` | kg/m³ | 1 lu (lattice unit) | Reference density |

**Note**: Speed of sound is **locked** at `c_s² = 1/3` (lattice units). This is NOT free — it's determined by the D2Q9/D3Q19/etc stencil.

### Dimensionless Numbers — 无量纲数

Once dx, dt, ρ₀ are chosen, ALL dimensionless numbers are fixed:

| Number | Formula | Lattice Form | Invariance |
|--------|---------|--------------|------------|
| **Reynolds** | `Re = U·D/ν` | `Re = u_lu·D_lu/ν_lu` | **Must match** between physics and simulation |
| **Mach** | `Ma = u/c` | `Ma_lu ≈ Ma_phys × (c_phys/c_s,lat)` | Error ~O(Ma²) |
| **Prandtl** | `Pr = ν/α` | `Pr = ν_lu/α_lu` | Must match for heat transfer |
| **Grashof** | `Gr = gβΔT L³/ν²` | `Gr = ...` | For buoyancy-driven flows |

**Key Insight**: Unlike traditional CFD, you **cannot independently control Re AND Ma** in standard LBM. The relationship is:
```
Ma_lu ≈ Ma_phys × √(γ/3) × √(p_ref/(ρ₀,c_s,lat²))
```

---

## 🎯 Design Strategy — 设计策略

### Standard Approach (Recommended)

1. **Fix Reynolds number first** (usually given by experiment/geometry)
2. **Choose dx** based on resolution requirements (e.g., 20+ cells per特征长度)
3. **Compute required ν_lu**: From `Re = U_phys·D_phys/ν_phys` → `ν_lu = ν_phys·dt/dx²`
4. **Set ω (relaxation time)**: `ω = 1/(3ν_lu + 0.5)` (for BGK)
5. **Check Mach number**: If `Ma_lu > 0.3`, reduce velocity or increase sound speed
6. **Iterate**: Adjust dt/dx until both Re and Ma are acceptable

### Example Calculation — 计算示例

**Problem**: Simulate jet flow with D = 2 mm, u = 0.094 m/s, ν = 1.5e-5 m²/s

**Step-by-step**:
1. Compute Re: `Re = 0.094 × 0.002 / 1.5e-5 = 12.5`
2. Choose D_lu = 20 cells → dx = 0.002/20 = 1e-4 m
3. Pick u_lu = 0.02 (typical for stability)
4. Solve for dt: `dt = dx/u_lu × u_phys/U_lu = 1e-4/0.02 × 0.094 = 4.7e-4 s`
5. Compute ν_lu: `ν_lu = ν_phys·dt/dx² = 1.5e-5 × 4.7e-4 / (1e-4)² = 0.032`
6. Check ω: `ω = 1/(3×0.032 + 0.5) = 1/1.496 ≈ 0.668` (stable!)
7. Check Ma: `Ma_lu = u_lu/√(c_s²) = 0.02/√(1/3) ≈ 0.035 << 0.3` ✓

**Result**: 
- dx = 1e-4 m, dt = 4.7e-4 s → Nu = dt/dx² = 4.7
- ν_lu = 0.032, ω = 0.668
- Re = 12.5 (exactly matches target!)
- Ma ≈ 0.035 (well within safe range)

---

## 📐 Common Conversions — 常用转换公式

### Velocity
```
v_lu = v_si × (dt/dx)

Example: v = 0.094 m/s, dx = DT = 5e-4 m
→ v_lu = 0.094 × (5e-4)/(5e-4) = 0.094 lu
```

### Viscosity
```
ν_lu = ν_si × (dt/dx²)

Example: ν = 1.5e-5 m²/s, dx = 5e-4, dt = 5e-4
→ ν_lu = 1.5e-5 × (5e-4)/(5e-4)² = 1.5e-5 / 5e-4 = 0.03 lu
```

### Density
```
ρ_lu = ρ_si / ρ₀

If ρ₀ = 1.0 kg/m³ (default):
ρ_lu = ρ_si (numerically same)
```

### Temperature (ideal gas EOS)
```
θ = T/T_ref

Where T_ref = P_ref/(R_specific·ρ₀) for ideal gas
```

---

## 🛠️ Practical Guidelines — 实用指南

### Resolution Requirements — 分辨率要求

| Geometry Feature | Minimum Grid Points | Recommended | Notes |
|------------------|---------------------|-------------|-------|
| Characteristic length (D) | 10 | 20+ | More points → better accuracy |
| Boundary layer | 10/δ* | 20-50/δ* | Depends on Reynolds number |
| Thin structures | 3-5 cells thick | 10+ cells | Avoid numerical diffusion |
| Curved surfaces | See curvature | 5°/cell max | Use sub-cell refinement if needed |

### Stability Tips — 稳定性提示

1. **Keep ω < 1.8** (BGK) → ensures τ > 0.5
   ```
   ν_lu < 0.4167 (since ω = 1/(3ν+0.5))
   ```

2. **Avoid very small ν_lu** (< 0.004) → numerical noise dominates
   - Causes: Too large viscosity in physical units
   - Fix: Increase dx or decrease dt

3. **Check Mach number**: Keep Ma_lu < 0.3 (ideally < 0.1)
   - High Ma → compressibility errors
   - Low Ma → poor signal-to-noise ratio

4. **Grid uniformity**: Ensure smooth transitions, avoid sudden changes
   - Grading ratio < 1.2 recommended
   - Use stretching functions for boundary layers

### Physical Constraints — 物理限制

#### Weakly Compressible Regime (Standard LBM)
```
✓ Works well: Ma < 0.3
✓ Density fluctuations: δρ/ρ₀ ~ O(Ma²)
✓ Pressure scale: p = c_s²·ρ (c_s² = 1/3 locked)
```

#### High Mach Numbers (Advanced)
```
✗ Not supported without modifications
✓ Requires: Multiple distribution functions, entropy-based schemes
✓ Alternative: Use weakly compressible regime with artificial compressibility
```

---

## ⚠️ Common Pitfalls — 常见陷阱

### Trap 1: Confusing Physical vs. Lattice Units
```yaml
# ❌ WRONG
initialCondition:
  flow:
    velocity: [0.094, 0.0, 0.0]  # SI value directly!
    
# ✅ CORRECT
basic:
  units: si                       # ← Declare SI units!
initialCondition:
  flow:
    velocity: [0.094, 0.0, 0.0]   # Automatically converted to lattice
```

The loader will convert: `v_lu = v_si × dt/dx`

### Trap 2: Ignoring Mesh Resolution
```python
# Before: dx = 5e-4 m, Re = 12.5
dx_new = 2.5e-4 m  # Twice finer!

# What changes?
# ν_lu stays same: 0.032
# But Re computation needs adjustment!
Re_new = u_lu·D_lu/ν_lu  # D_lu doubled, so Re increases!

# Solution: Adjust velocity to maintain Re
u_lu_new = u_lu_old × 0.5  # Halve velocity
```

### Trap 3: Overlooking Temperature Effects
When using variable properties:
```yaml
flowProperties:
  viscosity:
    type: sutherland
    temperature_reference: 300  # K
    
# At higher temperatures, ν increases → ω decreases → stability issues!
```

Always check:
```bash
# After setting T fields
compute effective ω across domain
if any ω > 1.9: WARNING! Risk of instability
```

---

## 📊 Reference Tables — 参考表

### Typical Values — 典型值

| Quantity | SI Range | Lattice Equivalent | Comments |
|----------|----------|-------------------|----------|
| Water ν | 1e-6 m²/s | 0.0003 - 0.1 | Depends on dx/dt |
| Air ν | 1.5e-5 m²/s | 0.0045 - 0.3 | Similar scaling |
| Oil ν | 1e-4 to 1e-2 | Can exceed stability limits! | May need fine mesh |
| v_jet | 0.01 - 10 m/s | 0.001 - 0.3 lu | Keep below 0.5 lu |

### Conversion Examples — 转换示例

#### Case A: Water Flow in Pipe
```yaml
DX: 1e-3              # 1 mm grid
DT: 5e-4              # 0.5 ms time step
ρ: 1000               # Water density kg/m³
ν: 1e-6               # Kinematic viscosity m²/s

→ Lattice:
nu_lu = 1e-6 × 5e-4 / (1e-3)² = 0.0005  ← Very low!
ω     = 1/(3×0.0005+0.5) = 1.98         ← Near unstable!
```

**Solution**: Increase viscosity artificially or use different scheme (MRT/ESLBMM)

#### Case B: Jet in Air
```yaml
DX: 5e-4              # 0.5 mm grid
DT: 5e-4              
ν_air: 1.5e-5         
u_jet: 0.094          # m/s

→ Lattice:
nu_lu = 1.5e-5 × 5e-4 / (5e-4)² = 0.03  ← Good!
ω     = 1/(3×0.03+0.5) = 0.668          ← Stable
u_lu  = 0.094 × 5e-4/5e-4 = 0.094       ← Reasonable
```

---

## 🧪 Validation Checklist — 验证清单

Before running production simulations:

- [ ] Calculate Re from physical parameters
- [ ] Verify Re matches expected value from lattice params
- [ ] Check ω is in stable range (0.6-1.6 typical)
- [ ] Confirm Ma < 0.3 (preferably < 0.1)
- [ ] Validate boundary conditions don't introduce artifacts
- [ ] Run convergence study (coarse→fine grids)
- [ ] Compare with analytical/experimental results

---

## 📚 Further Reading — 延伸阅读

### Recommended References
1. Sukop & Thorne, "Lattice Boltzmann Method" — Theory foundation
2. Krüger et al., "The Lattice Boltzmann Method" — Comprehensive treatment
3. Cramer et al. papers on porous media simulations
4. OpenFOAM porousGasificationFoam tutorials

### Internal Documentation
- [`docs/config/velocity_profile.md`](../config/velocity_profile.md) — Non-uniform inlet profiles
- [`tests/docs/experiments/*`](../../tests/docs/experiments/) — Experimental validation reports
- [`CONTRIBUTING.md`](../../CONTRIBUTING.md) — Architecture and design decisions

---

**Last Updated**: see `git log -1 -- docs/dev/units_guide.md`  
**Author**: Sylvain (ZeshiYUE)  
**Review Cycle**: Quarterly, or when adding new physics models

# Checkpoint Restart Guide

**Status:** ✅ Complete  
**Last Updated:**  
**Version:** v.2

---

## 📖 Overview

This guide explains how to use checkpoint/restart functionality in LBM solver, best practices for saving/loading simulation states, and troubleshooting common issues.

### Why Use Checkpoints?

1. **Long Simulations**: Break lengthy runs into manageable chunks
2. **Fault Tolerance**: Resume from last save if crash occurs
3. **Parameter Studies**: Save state, then run multiple variations
4. **Pause/Resume**: Stop and start simulations at convenient times

---

## 🔧 Enabling Checkpoints

### Basic Configuration

```yaml
outputControl:
  checkpoint:
    enabled: true           # Enable checkpoint feature
    interval: 1000          # Save every 1000 steps
    path: ./runs/checkpoint # Directory for checkpoints
```

### Full Example

```yaml
basic:
  units: si
  dimension: 2
  arch: cpu

timeControl:
  startTime: 0
  endTime: 10000            # Total steps desired
  DT: 5e-4

outputControl:
  vtk:
    interval: 5000          # VTK saves less frequently
    path: ./runs/vtk
  
  snapshot:
    interval: 5000
    path: ./runs/snapshot
  
  log:
    interval: 1000          # Console log frequency
  
  checkpoint:
    enabled: true           # ← Enable this
    interval: 1000          # ← Save every N steps
    path: ./runs/checkpoint # ← Storage location
```

---

## 💾 Checkpoint File Structure

### What Gets Saved

When a checkpoint is created, the following data is stored:

1. **Grid State**:
   - `f_comp[NR][NZ][9]` - Distribution functions (D2Q9) or `f_comp[NR][NZ][19]` (D3Q19)
   - `F_comp` - Force terms
   - `G_comp` - Scalar distributions (if temperature/chemistry enabled)

2. **Macroscopic Fields**:
   - `rho` - Density field
   - `v[3]` - Velocity components (x, y, z)
   - `TF_S` - Fluid temperature (if enabled)
   - `TS_S` - Solid temperature (if enabled)

3. **Species Data**:
   - `sp_S[k][N]` - Species mass fractions/concentrations
   - `sp_FIX_S[k][N]` - Fixed species storage

4. **Simulation Metadata**:
   - Current step number
   - Current time
   - Solver flags (MRT/BGK streaming mode)
   - Module flags (temperature/chemistry/radiation enabled?)
   - Poro model type
   - Diffusion form (mass_fraction/concentration)

5. **Geometry & BCs**:
   - Boundary condition types
   - Porous media parameters
   - Domain geometry

### File Location

Checkpoints are saved as `.npz` (NumPy compressed format):

```
./runs/checkpoint/
├── step_000000.npz   # Initial state (step 0)
├── step_001000.npz   # After 1000 steps
├── step_002000.npz   # After 2000 steps
└── ...
```

---

## ▶️ Starting a New Simulation from Checkpoint

### Method 1: Automatic Restart (Recommended)

When running a new simulation, the solver automatically looks for existing checkpoints:

```bash
# Run simulation - will auto-detect latest checkpoint
lbm -c my_config.yaml --restart auto
```

**Behavior**:
- If checkpoint directory exists → loads latest file
- If no checkpoints found → starts from scratch
- Prints warning if checkpoint too old (warning only, continues)

### Method 2: Specify Checkpoint Explicitly

```bash
# Start from specific checkpoint
lbm -c my_config.yaml --restart ./runs/checkpoint/step_001000.npz
```

Or in config:
```yaml
outputControl:
  checkpoint:
    restartPath: ./runs/checkpoint/step_001000.npz  # Specific file to load
```

### Method 3: Continue Previous Simulation

If you stopped mid-simulation:
```bash
# Just run normally - auto-resumes from last checkpoint
lbm -c my_config.yaml
```

The solver detects:
- Existing checkpoint files
- Continuation needed (endTime not reached)
- Automatically resumes from last checkpoint

---

## ⚙️ Best Practices

### 1. Choose Appropriate Interval

**Guideline**: Balance between file size and recovery granularity.

| Simulation Length | Recommended Interval | Reason |
|------------------|---------------------|--------|
| Short (< 10k steps) | Every 1000 steps | Small total size |
| Medium (10k-100k) | Every 5000 steps | Good compromise |
| Long (> 100k) | Every 10000+ steps | Avoid many small files |

**Example**:
```yaml
# For 50000 step simulation
outputControl:
  checkpoint:
    interval: 5000    # Creates ~10 checkpoint files
```

### 2. Manage Storage Space

Checkpoint size grows with (cell count × number of saved fields), so measure it in
your own run directory before planning storage:

```bash
# Clean up old checkpoints after successful completion
rm runs/checkpoint/step_*.npz   # Keep only recent ones

# Or keep all (for parameter studies)
ls -lh runs/checkpoint/         # Check size before deleting
```

**Tip**: Monitor disk usage during long runs:
```bash
du -sh runs/checkpoint/*
```

### 3. Verify Checkpoint Integrity

Always verify loaded checkpoint:
```python
import numpy as np

ckpt = np.load('./runs/checkpoint/step_001000.npz')
print("Keys:", ckpt.files)
print("Step:", ckpt['current_step'])
print("Time:", ckpt['current_time'])
print("Fields:", [key for key in ckpt.files if 'comp' in key])
```

**Critical Checks**:
- All expected fields present
- Dimensions match current config
- Step number reasonable

### 4. Organize by Project

Use separate directories for different projects:
```
projects/
├── project_alpha/
│   ├── configs/
│   └── runs/
│       ├── checkpoint/
│       ├── vtk/
│       └── snapshot/
└── project_beta/
    ├── ...
```

---

## 🔄 Checkpoint Compatibility

### Cross-Version Compatibility

**Rule**: Checkpoints from older versions generally work, but NOT vice versa.

```
Older version → Newer version    ✅ Compatible
Newer version → Older version     ❌ May fail (missing fields)
```

**Recommendation**: Always upgrade checkpoint files when updating solver version:
```bash
# Load old checkpoint in new solver
lbm -c config.yaml --restart old_checkpoint.npz

# Check that fields loaded correctly (verify output)
```

### Format Version Tracking

Each checkpoint includes metadata:
```python
ckpt = np.load('step_001000.npz')
print("Format version:", ckpt['format_version'])  # e.g., 3
print("LBM version:", ckpt['solver_version'])      # e.g., ""
```

**If versions mismatch**: You'll get error like:
```
ValueError: Checkpoint format version 2 incompatible with solver version 3
Solution: Either downgrade solver OR convert checkpoint
```

### Common Incompatibilities

| Change Type | Impact on Checkpoints | Action Needed |
|------------|----------------------|---------------|
| Grid resolution changed | ❌ Incompatible | Re-run from scratch |
| Solver type changed (BGK→MRT) | ✅ Works | No conversion needed |
| Modules added (new physics) | ✅ Loads old state | New modules start from defaults |
| Config structure changed | ⚠️ Partial | Manual config update may be needed |

---

## ⚠️ Troubleshooting

### Issue 1: Checkpoint Not Loading

**Symptoms**: 
```
ERROR: Cannot find checkpoint file at specified path
```

**Causes**:
- Wrong path specified
- Checkpoint file doesn't exist yet
- Permission denied

**Solutions**:
```bash
# Verify checkpoint exists
ls -la runs/checkpoint/

# Try automatic detection
lbm -c config.yaml --restart auto

# Check permissions
chmod +x runs/checkpoint/*.npz
```

---

### Issue 2: Memory Allocation Failure

**Symptoms**:
```
ERROR: Cannot allocate memory for checkpoint loading
```

**Causes**:
- Insufficient RAM
- Too many fields loaded
- Corrupted checkpoint file

**Solutions**:
1. Reduce grid size temporarily to test
2. Close other applications
3. Use machine swap space (slow but works)
4. Delete unnecessary fields from checkpoint before loading

**Prevention**:
```yaml
# Configure smaller checkpoint scope
outputControl:
  checkpoint:
    saveAllFields: false    # Only save essential fields
```

---

### Issue 3: Mismatch Between Checkpoint and Current Config

**Symptoms**:
```
ERROR: Checkpoint grid size (100,100) does not match current config (200,100)
```

**Causes**:
- Changed domain geometry
- Modified grid resolution
- Different boundary conditions

**Solutions**:

**Option A**: Restore original config
```yaml
# Temporarily restore original geometry
spaceControl:
  geometry: [1.0, 1.0]  # Original size
  DX: 1e-2              # Original resolution
```

**Option B**: Interpolate data (advanced)
```python
import numpy as np
from scipy.interpolate import RegularGridInterpolator

# Load old checkpoint
old_ckpt = np.load('old_checkpoint.npz')

# Create interpolation function
interp = RegularGridInterpolator(
    (x_old, y_old),
    old_ckpt['field_data'])

# Map to new grid
new_x = np.linspace(0, Lx_new, nx_new)
new_y = np.linspace(0, Ly_new, ny_new)
new_field = interp(grid_to_points(new_x, new_y))

# Save as new checkpoint (manual process)
```

---

### Issue 4: Time Divergence After Restart

**Symptoms**:
```
Temperature spikes immediately after checkpoint reload
Density oscillates wildly
```

**Causes**:
- Checkpoint corrupted
- Floating point precision loss
- Time step inconsistency
- Physics module state mismatch

**Solutions**:
1. Verify checkpoint integrity (checksum validation)
2. Reduce time step after restart
3. Monitor first 100 steps carefully
4. Consider using double precision (slower but more accurate)

```yaml
# More conservative time step after restart
timeControl:
  DT: 2.5e-4    # Halve from original 5e-4
```

---

### Issue 5: Multiple Checkpoints Conflicting

**Symptoms**:
```
WARNING: Multiple checkpoint files found—using most recent
```

**Best Practice**: Maintain only one active checkpoint directory:
```bash
# Clean unused checkpoints
find runs/ -name "backup_*" -exec rm {} \;

# Keep only primary checkpoint folder
mkdir -p runs/checkpoint_primary
mv runs/checkpoint/*.npz runs/checkpoint_primary/
```

---

## 🔬 Advanced Usage

### Parallel Checkpointing

For distributed simulations:

```yaml
outputControl:
  checkpoint:
    parallelMode: partitioned  # Each MPI rank saves its portion
    aggregateDir: ./parallel_checkpoints
```

**Benefits**:
- Smaller individual files
- Can resume partial runs
- Better fault tolerance

**Trade-offs**:
- Slightly slower I/O
- More complex management

---

### Incremental Checkpointing

Save only changed portions of state:

```yaml
outputControl:
  checkpoint:
    incremental: true
    threshold: 1e-8           # Change detection threshold
    compress: lz4             # Compression algorithm
```

**When Useful**:
- Very long simulations
- Limited storage space
- Frequent saves needed

---

### Custom Checkpoint Triggers

Define custom events to trigger saves:

```yaml
outputControl:
  checkpoint:
    triggeredBy:
      - event: max_temperature_exceeded
        action: save_checkpoint
      - event: convergence_satisfied
        action: save_checkpoint_and_stop
```

**Example Logic**:
```python
def check_triggers(state):
    if state.max_T > 1000:
        save_checkpoint(f"peak_temp_{state.step}.npz")
    if state.residual < 1e-10:
        save_checkpoint("converged.npz")
        return True  # Stop simulation
```

---

## 📝 Command Line Options

### Available Restart Flags

| Flag | Description | Example |
|------|-------------|---------|
| `--restart auto` | Auto-detect latest checkpoint | Standard usage |
| `--restart <file>` | Load specific checkpoint | `--restart step_001000.npz` |
| `--skip-preflight` | Skip preflight checks | Fast restart testing |
| `--verbose` | Detailed restart diagnostics | Debugging |

### Combined Options

```bash
# Full restart with verification
lbm -c config.yaml --restart auto --verbose

# Quick restart without checks
lbm -c config.yaml --restart step_001000.npz --skip-preflight
```

---

## 🎯 Workflow Examples

### Example 1: Long-running Simulation Split Across Sessions

```yaml
# Original config (day 1)
basic:
  units: si
  dimension: 2
  arch: cpu

timeControl:
  startTime: 0
  endTime: 24000
  DT: 1e-3

outputControl:
  checkpoint:
    enabled: true
    interval: 2000        # Save every 2000 steps
    path: ./runs/my_config/checkpoint
```

**Day 2**: Continue from last checkpoint
```bash
lbm -c my_config.yaml --restart auto
```

**Result**: Automatically continues from step where left off

---

### Example 2: Parameter Study with Checkpoints

```bash
# Run base case (save checkpoint at step 1000)
lbm -c case_base.yaml

# Extract checkpoint for modified runs
cp runs/checkpoint/step_001000.npz modified_case_start.npz

# Run variations from same initial state
lbm -c case_variant_1.yaml --restart modified_case_start.npz
lbm -c case_variant_2.yaml --restart modified_case_start.npz
lbm -c case_variant_3.yaml --restart modified_case_start.npz
```

**Advantage**: All variations start from identical state → fair comparison

---

### Example 3: Emergency Recovery

**Scenario**: Power outage during long run

1. System restarts
2. Resume simulation:
```bash
lbm -c config.yaml --restart auto
```

**Outcome**: Simulation continues from last checkpoint (may lose last few seconds)

---

## 🔐 Security Considerations

### Checkpoint File Protection

Checkpoints contain sensitive simulation data:

```bash
# Encrypt checkpoint files
gpg -c runs/checkpoint/step_*.npz

# Decrypt when needed
gpg -d encrypted_file.gz > unencrypted_file.npz
```

**Access Control**:
```bash
chmod 600 runs/checkpoint/*.npz  # Owner read/write only
chown user:group runs/checkpoint/
```

### Backup Strategy

```bash
# Daily backup script
#!/bin/bash
tar -czf checkpoint_backup_$(date +%Y%m%d).tar.gz runs/checkpoint/

# Rotate weekly backups
find runs/backup -mtime +7 -delete  # Delete old backups
```

---

## 📊 Performance Impact

### Checkpoint Overhead

Save cost scales with checkpoint size (cell count × saved fields) and with the speed
of the filesystem holding the checkpoint directory, so it is hardware-dependent —
measure it in your own run instead of assuming fixed numbers. Choose the interval so
that saves stay a small fraction of total wall time.

**Optimization Tips**:
- Increase interval for large grids
- Use compression (faster I/O, larger files)
- Separate checkpoint directory from main computation

---

## 🆘 Getting Help

### Diagnostic Commands

```bash
# Validate config before a restart
lbm -c config.yaml --check-config

# List available checkpoints
ls -lh runs/checkpoint/step_*.npz

# Inspect checkpoint contents
python -c "import numpy as np; print(np.load('step_001000.npz').files)"
```

### Error Reference

See [`error_reference.md`](./error_reference.md) for detailed error messages related to checkpoint failures.

---

## 📚 Related Documentation

- [Validation Rules](./validation_guide.md) - Configuration validation
- [Error Reference](./error_reference.md) - Comprehensive error codes
- [Multiphysics Coupling](../config/multiphysics.md) - Multi-physics setup
- [Units Guide](./units_guide.md) - Unit conversion rules

---

**Last Updated**:  
**Version**: v.2  
**References**: [`SimulationRunner`](../../src/LBM/run/runner.py) (restore via `import_checkpoint`, write via `export_checkpoint`; per-format implementations in `src/LBM/LBM2D/_io_output.py`, `src/LBM/LBM3D/_io_output.py`, `src/LBM/LBM_ax/_io.py`)

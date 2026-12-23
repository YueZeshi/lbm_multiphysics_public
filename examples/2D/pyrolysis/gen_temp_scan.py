#!/usr/bin/env python3
"""Generate and optionally run Park 2010 temperature scan configs."""
import math
import os

import yaml

BASE = '/mnt/d/yzs/lbm/examples/2D/pyrolysis/runs'
TEMPLATE = f'{BASE}/T633/config.yaml'
TEMPS = {
    'T633': 633,
    'T683': 683,
    'T736': 736,
    'T783': 783,
    'T831': 831,
    'T879': 879,
}

R = 8.314

for name, T in TEMPS.items():
    dst = f'{BASE}/{name}_LBM'
    os.makedirs(dst, exist_ok=True)

    with open(TEMPLATE) as f:
        config = yaml.safe_load(f)

    config['basic']['name'] = f'Park_{name}_LBM'

    # Update temperature
    config['radiationProperties']['Tambient'] = T
    for face in ['left', 'down', 'up']:
        config['boundaryCondition'][face]['thermalFluid']['value'] = T

    # Compute appropriate endTime based on kinetics
    k1 = 1.08e10 * math.exp(-148000/(R*T))
    k2 = 4.38e9 * math.exp(-152700/(R*T))
    k3 = 3.75e6 * math.exp(-111700/(R*T))
    k_total = k1 + k2 + k3
    hl = math.log(2) / k_total

    # endTime = 5 half-lives + thermal diffusion time (~10s)
    end_time = max(20, int(5 * hl + 10))
    end_time = min(end_time, 500)  # cap at 500s

    config['timeControl']['endTime'] = end_time

    # Sampling interval: aim for ~40 data points
    sample_interval = max(1, end_time // 40)
    config['sampling']['interval'] = sample_interval
    config['outputControl']['log']['interval'] = max(1, end_time // 20)
    config['outputControl']['vtk']['interval'] = max(1, end_time // 10)

    with open(f'{dst}/config.yaml', 'w') as f:
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    steps = end_time / float(config['timeControl']['DT'])
    print(f"{name}: T={T}K, k={k_total:.2e}/s, t½={hl:.1f}s, endTime={end_time}s, {steps:.0f} steps")

print("\nConfigs generated. To run:")
for name in ['T633', 'T683', 'T736', 'T783']:
    print(f"  cd {BASE}/{name}_LBM && uv run lbm -c config.yaml -v 1")

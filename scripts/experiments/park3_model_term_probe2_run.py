"""Run the phase-2 879 K probe legs: species-D bracket and solid-volume weighting.

Role:
    Execute item 1 and item 2 of the 2026-10-29 plan (user: "列计划执行"):

    * ``dlow``  — every fluid species diffusivity divided by 6.375, i.e. the
      value a ``D ∝ T^1.75`` law would give at 305 K instead of 879 K.  This
      brackets the omitted temperature dependence without changing the solver:
      the ax species transport carries one constant ``D`` per leg.
    * ``dhigh`` — the same value multiplied by 6.375 (the 879 K end).
    * ``solid`` — ``radiationProperties.bandVolumeWeighting: solid``, the opt-in
      split of the band power by absorbing *solid* volume instead of cell
      volume (``continuous_band_weights(..., solid_fraction=occupancy)``).

    Everything else is the aligned T879 input set, so each leg differs from the
    2026-10-28 ``base`` leg by exactly one knob.

Source tree:
    The legs run on commit ``28a670f3`` (the pinned tree of the aligned six-leg
    series) plus a three-file overlay from the working tree:
    ``src/LBM/GEO/sdf.py``, ``src/LBM/app.py``, ``src/LBM/config/_config_validator.py``.
    The overlay only *adds* the opt-in ``bandVolumeWeighting`` key; the default
    path must stay bit identical, which this script checks before running and
    records in ``manifest.json`` (that is what lets ``base`` from 2026-10-28
    remain the reference leg).
Callers:
    Invoked directly with the repository virtualenv Python:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_probe2_run.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'configs/park3_ofaligned_2026-10-28/T879.yaml'
CONFIG_DIR = ROOT / 'configs/park3_modelterm_probe2_2026-10-29'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe2_2026-10-29'
RUNS = ROOT / 'runs/park3_modelterm_probe2_2026-10-29'
REV = '28a670f3'
PINNED = ROOT / '_tmp/wstmp/park3_ofaligned_source_28a670f3'
OVERLAY = ROOT / '_tmp/wstmp/park3_phase2_source_28a670f3_overlay'
OVERLAY_FILES = ('src/LBM/GEO/sdf.py', 'src/LBM/app.py', 'src/LBM/config/_config_validator.py')
REFERENCE_CKPT = ROOT / 'runs/park3_ofaligned_2026-10-28/ckpt_T879/step_0000000.npz'
DX = 0.001
RADIUS = 12.7e-3
Z_CENTRE = 0.150
ABSORPTION = 180.0
BAND = 1.5e-3
END_TIME = 100.0
CKPT_INTERVAL = 10.0
SAMPLE_INTERVAL = 2.0
D_REF = 0.000108306182872            # 879 K constant in the aligned config
T_RATIO = (879.0 / 305.0) ** 1.75    # = 6.3749... the T^1.75 span

LEGS = [
    ('dlow', 'species D divided by 6.375 (the 305 K end of D ~ T^1.75)', 'diffusion', 1.0 / T_RATIO),
    ('dhigh', 'species D multiplied by 6.375 (the 879 K end of D ~ T^1.75)', 'diffusion', T_RATIO),
    ('solid', 'band power split by solid volume (bandVolumeWeighting: solid)', 'weighting', None),
]


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f'expected exactly one {old!r}, found {count}')
    return text.replace(old, new)


def build_config(tag: str, kind: str, factor: float | None) -> Path:
    text = BASE.read_text(encoding='utf-8')
    text = replace_once(text, '  endTime: 500.0', f'  endTime: {END_TIME:g}')
    text = replace_once(
        text,
        '  output_dir: runs/park3_ofaligned_2026-10-28/T879\n  interval: 10.0',
        f'  output_dir: runs/park3_modelterm_probe2_2026-10-29/{tag}'
        + f'\n  interval: {SAMPLE_INTERVAL:g}',
    )
    text = replace_once(
        text,
        '    interval: 1000000000\n    path: runs/park3_ofaligned_2026-10-28/ckpt_T879',
        f'    interval: {CKPT_INTERVAL:g}\n    path: runs/park3_modelterm_probe2_2026-10-29/ckpt_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/vtk_T879',
        f'    path: runs/park3_modelterm_probe2_2026-10-29/vtk_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/snap_T879.yaml',
        f'    path: runs/park3_modelterm_probe2_2026-10-29/snap_{tag}.yaml',
    )
    if kind == 'diffusion':
        value = D_REF * float(factor)
        old = f'        value: {D_REF!r}'
        if old not in text:
            raise ValueError(f'leg {tag}: {old!r} is not in the base config')
        count = text.count(old)
        if count != 4:
            raise ValueError(f'leg {tag}: expected 4 species diffusivities, found {count}')
        text = text.replace(old, f'        value: {value!r}')
    elif kind == 'weighting':
        text = replace_once(
            text,
            '  bandAbsorption: 180.0\n',
            '  bandAbsorption: 180.0\n  bandVolumeWeighting: solid\n',
        )
    else:  # pragma: no cover - programming error
        raise ValueError(f'leg {tag}: unknown kind {kind!r}')
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / f'T879_{tag}.yaml'
    config.write_text(text, encoding='utf-8', newline='\n')
    return config


def overlay_source() -> Path:
    """Commit-pinned tree 28a670f3 plus the opt-in weighting overlay."""
    if not (PINNED / 'src/cli.py').is_file():
        pinned_zip = PINNED / 'source.zip'
        PINNED.mkdir(parents=True, exist_ok=True)
        subprocess.run(['git', 'archive', '--format=zip', f'--output={pinned_zip}', REV, 'src'],
                       cwd=ROOT, check=True)
        import zipfile
        with zipfile.ZipFile(pinned_zip) as source:
            source.extractall(PINNED)
    if OVERLAY.exists():
        shutil.rmtree(OVERLAY)
    shutil.copytree(PINNED, OVERLAY)
    for rel in OVERLAY_FILES:
        target = OVERLAY / rel
        if not target.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, target)
    return OVERLAY / 'src'


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def inertness_check() -> dict:
    """Default-path weights must be bit identical between pinned and overlay."""
    checkpoint = np.load(REFERENCE_CKPT)
    occ = np.clip(checkpoint['solid'].astype(np.float64), 0.0, 1.0)
    nx, nz = occ.shape
    solid = occ > 0.0
    r = (np.arange(nx) + 0.5) * DX
    vol = (2.0 * np.pi * r * DX * DX)[:, None] * np.ones((1, nz))
    pinned = _load_module('pinned_sdf', PINNED / 'src/LBM/GEO/sdf.py')
    overlay = _load_module('overlay_sdf', OVERLAY / 'src/LBM/GEO/sdf.py')
    sdf = pinned.sphere_sdf_ax(nx, nz, DX, RADIUS, (0.0, Z_CENTRE))
    w_ref, gain_ref = pinned.continuous_band_weights(
        sdf, solid, DX, ABSORPTION, BAND, cell_volume=vol)
    w_new, gain_new = overlay.continuous_band_weights(
        sdf, solid, DX, ABSORPTION, BAND, cell_volume=vol)
    w_solid, _ = overlay.continuous_band_weights(
        sdf, solid, DX, ABSORPTION, BAND, cell_volume=vol, solid_fraction=occ)
    band = solid & (sdf <= BAND)
    dtdt_cell = w_ref[band] / (vol[band] * occ[band])
    dtdt_solid = w_solid[band] / (vol[band] * occ[band])
    return {
        'weights_bit_identical': bool(np.array_equal(w_ref, w_new)),
        'gain_identical': bool(gain_ref == gain_new),
        'band_cells': int(band.sum()),
        'band_solid': float(solid.sum()),
        'gain': float(gain_ref),
        'dTdt_spread_cell': float(dtdt_cell.max() / dtdt_cell.min()),
        'dTdt_spread_solid': float(dtdt_solid.max() / dtdt_solid.min()),
        'occupancy_min_in_band': float(occ[band].min()),
        'weights_sum_solid_split': float(w_solid.sum()),
    }


def main() -> None:
    only = set(sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    src = overlay_source()
    check = inertness_check()
    if not check['weights_bit_identical'] or not check['gain_identical']:
        raise SystemExit(f'overlay changes the default band path: {check}')
    env = dict(
        os.environ,
        PYTHONPATH=str(src),
        PYTHONIOENCODING='utf-8',
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        NUMEXPR_NUM_THREADS='1',
        VECLIB_MAXIMUM_THREADS='1',
        TI_CPU_MULTI_THREAD='0',
        TI_CPU_MAX_NUM_THREADS='1',
    )
    manifest = {
        'source_commit': REV,
        'overlay_files': {
            rel: hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() for rel in OVERLAY_FILES
        },
        'inertness_check': check,
        'end_time_s': END_TIME,
        'ckpt_interval_s': CKPT_INTERVAL,
        'sample_interval_s': SAMPLE_INTERVAL,
        'd_ref_m2_s': D_REF,
        'temperature_ratio_879_305_pow_1p75': T_RATIO,
        'legs': {},
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for tag, purpose, kind, factor in LEGS:
        if only and tag not in only:
            continue
        config = build_config(tag, kind, factor)
        record = {'tag': tag, 'purpose': purpose, 'kind': kind,
                  'config': config.relative_to(ROOT).as_posix(),
                  'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                  'source_commit': REV,
                  'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        if kind == 'diffusion':
            record['diffusivity_m2_s'] = D_REF * float(factor)
        exit_path = OUT / f'{tag}_exit.json'
        if exit_path.is_file() and json.loads(exit_path.read_text(encoding='utf-8')).get('returncode') == 0:
            print(json.dumps({'tag': tag, 'skipped': 'already done'}), flush=True)
            continue
        start = time.time()
        with (OUT / f'{tag}.log').open('w', encoding='utf-8', newline='\n') as log:
            result = subprocess.run([sys.executable, '-u', '-X', 'utf8', str(src / 'cli.py'), '-c', str(config)],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                    encoding='utf-8')
        record.update(returncode=result.returncode, wall_seconds=round(time.time() - start, 3))
        exit_path.write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
        manifest['legs'][tag] = record
        (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        print(json.dumps(record), flush=True)


if __name__ == '__main__':
    main()

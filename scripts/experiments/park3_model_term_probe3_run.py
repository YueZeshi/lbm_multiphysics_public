"""Run the phase-3 879 K probe legs: extend the band support into the particle.

Role:
    Execute the "penetration depth" candidate that the 2026-10-29 phase-2 A/B
    pointed at: the band book truncates the absorbed power at
    ``bandThickness = 1.5 mm`` while OpenFOAM's P1 lets the absorbed flux reach
    into the particle.  Two legs, one knob each on top of the aligned T879 set:

    * ``deepcell``  — ``radiationProperties.bandSupport: particle`` with the
      historical cell-volume split.  Isolates the support change alone.
    * ``deepsolid`` — ``bandSupport: particle`` *and*
      ``bandVolumeWeighting: solid``.  The physically motivated book (power
      proportional to absorbing solid matter, profile still ``a_s*exp(-a_s*d)``).

    ``gain`` does not depend on the support, so both legs keep the SAME absorbed
    total as the 2026-10-28 ``base`` leg: the A/B changes WHERE the power lands,
    not how much is absorbed.  (Physically a real particle would also absorb
    more than the 1.5 mm shell; extending the total is a separate, confounding
    change and is deliberately not mixed in here.)

Source tree:
    commit ``28a670f3`` + the three-file overlay from the working tree
    (``sdf.py``, ``app.py``, ``_config_validator.py``).  ``inertness_check``
    proves the default (``support: shell``) weights are still bit identical, so
    the phase-1/phase-2 legs remain valid references.
Callers:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_probe3_run.py [leg ...]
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
CONFIG_DIR = ROOT / 'configs/park3_modelterm_probe3_2026-10-29'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe3_2026-10-29'
RUNS = ROOT / 'runs/park3_modelterm_probe3_2026-10-29'
REV = '28a670f3'
PINNED = ROOT / '_tmp/wstmp/park3_ofaligned_source_28a670f3'
OVERLAY = ROOT / '_tmp/wstmp/park3_phase3_source_28a670f3_overlay'
OVERLAY_FILES = ('src/LBM/GEO/sdf.py', 'src/LBM/app.py',
                 'src/LBM/config/_config_validator.py')
REFERENCE_CKPT = ROOT / 'runs/park3_ofaligned_2026-10-28/ckpt_T879/step_0000000.npz'
DX = 0.001
RADIUS = 12.7e-3
Z_CENTRE = 0.150
ABSORPTION = 180.0
BAND = 1.5e-3
END_TIME = 100.0
CKPT_INTERVAL = 10.0
SAMPLE_INTERVAL = 2.0

LEGS = [
    ('deepcell', 'bandSupport: particle, cell-volume split (support change only)'),
    ('deepsolid', 'bandSupport: particle + bandVolumeWeighting: solid'),
]


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f'expected exactly one {old!r}, found {count}')
    return text.replace(old, new)


def build_config(tag: str) -> Path:
    text = BASE.read_text(encoding='utf-8')
    text = replace_once(text, '  endTime: 500.0', f'  endTime: {END_TIME:g}')
    text = replace_once(
        text,
        '  output_dir: runs/park3_ofaligned_2026-10-28/T879\n  interval: 10.0',
        f'  output_dir: runs/park3_modelterm_probe3_2026-10-29/{tag}'
        + f'\n  interval: {SAMPLE_INTERVAL:g}',
    )
    text = replace_once(
        text,
        '    interval: 1000000000\n    path: runs/park3_ofaligned_2026-10-28/ckpt_T879',
        f'    interval: {CKPT_INTERVAL:g}\n    path: runs/park3_modelterm_probe3_2026-10-29/ckpt_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/vtk_T879',
        f'    path: runs/park3_modelterm_probe3_2026-10-29/vtk_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/snap_T879.yaml',
        f'    path: runs/park3_modelterm_probe3_2026-10-29/snap_{tag}.yaml',
    )
    extra = '  bandAbsorption: 180.0\n  bandSupport: particle\n'
    if tag == 'deepsolid':
        extra += '  bandVolumeWeighting: solid\n'
    text = replace_once(text, '  bandAbsorption: 180.0\n', extra)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / f'T879_{tag}.yaml'
    config.write_text(text, encoding='utf-8', newline='\n')
    return config


def overlay_source() -> Path:
    """Commit-pinned tree 28a670f3 plus the opt-in support overlay."""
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
    """Default-path weights bit identical; the new support really spans the body."""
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
    w_body, gain_body = overlay.continuous_band_weights(
        sdf, solid, DX, ABSORPTION, BAND, cell_volume=vol, support='particle')
    deep = solid & (sdf > BAND)
    band = solid & (sdf <= BAND)
    return {
        'weights_bit_identical': bool(np.array_equal(w_ref, w_new)),
        'gain_identical': bool(gain_ref == gain_new),
        'support_gain_identical': bool(gain_ref == gain_body),
        'support_weights_sum': float(w_body.sum()),
        'band_cells': int(band.sum()),
        'solid_cells': int(solid.sum()),
        'support_cells': int((w_body > 0.0).sum()),
        'power_share_beyond_band': float(w_body[deep].sum()),
        'power_share_core': float(w_body[solid & (sdf > 0.8 * RADIUS)].sum()),
        'gain': float(gain_ref),
    }


def main() -> None:
    only = set(sys.argv[1:])
    OUT.mkdir(parents=True, exist_ok=True)
    src = overlay_source()
    check = inertness_check()
    if not check['weights_bit_identical'] or not check['gain_identical']:
        raise SystemExit(f'overlay changes the default band path: {check}')
    if not check['support_gain_identical']:
        raise SystemExit(f'support changed the absorbed total: {check}')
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
        'legs': {},
    }
    (OUT / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    for tag, purpose in LEGS:
        if only and tag not in only:
            continue
        config = build_config(tag)
        record = {'tag': tag, 'purpose': purpose,
                  'config': config.relative_to(ROOT).as_posix(),
                  'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(),
                  'source_commit': REV,
                  'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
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

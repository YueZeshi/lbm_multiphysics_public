"""Run the short 879 K probe legs that verify the model-term claims.

Role:
    Produce checkpoint-resolved fields (every 10 s for 100 s) for the checks
    that point sampling cannot answer: the real-run radiative power, the
    band-vs-core temperature split, and the sensitivity to the solid capacity
    book and to the born-gas enthalpy term.
Callers:
    Invoked directly with the repository virtualenv Python:
    .venv/Scripts/python.exe scripts/experiments/park3_model_term_probe_run.py
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'configs/park3_ofaligned_2026-10-28/T879.yaml'
CONFIG_DIR = ROOT / 'configs/park3_modelterm_probe_2026-10-28'
OUT = ROOT / 'tests/docs/experiments/park3_modelterm_probe_2026-10-28'
RUNS = ROOT / 'runs/park3_modelterm_probe_2026-10-28'
REV = '28a670f3'
END_TIME = 100.0
CKPT_INTERVAL = 10.0
SAMPLE_INTERVAL = 2.0

# Each leg = (tag, human purpose, [(old, new), ...] applied to the aligned T879 config).
LEGS = [
    ('base', 'aligned T879, radiation + frozen capacity book + born-gas enthalpy', []),
    ('kraw', 'same but solid conductivity = OF raw 0.341/0.156 (alpha x1.667 at t=0)', [
        ('  conductivity: 0.2046', '  conductivity: 0.341'),
        ('  conductivity: 0.0936', '  conductivity: 0.156'),
    ]),
    ('nobirth', 'same but pyroMassSourceEnthalpy: false (born-gas enthalpy off)', [
        ('pyroMassSourceEnthalpy: true', 'pyroMassSourceEnthalpy: false'),
    ]),
]


def replace_once(text: str, old: str, new: str) -> str:
    count = text.count(old)
    if count != 1:
        raise ValueError(f'expected exactly one {old!r}, found {count}')
    return text.replace(old, new)


def build_config(tag: str, edits) -> Path:
    text = BASE.read_text(encoding='utf-8')
    text = replace_once(text, '  endTime: 500.0', f'  endTime: {END_TIME:g}')
    text = replace_once(
        text,
        '  output_dir: runs/park3_ofaligned_2026-10-28/T879\n  interval: 10.0',
        f'  output_dir: runs/park3_modelterm_probe_2026-10-28/{tag}'
        + f'\n  interval: {SAMPLE_INTERVAL:g}',
    )
    text = replace_once(
        text,
        '    interval: 1000000000\n    path: runs/park3_ofaligned_2026-10-28/ckpt_T879',
        f'    interval: {CKPT_INTERVAL:g}\n    path: runs/park3_modelterm_probe_2026-10-28/ckpt_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/vtk_T879',
        f'    path: runs/park3_modelterm_probe_2026-10-28/vtk_{tag}',
    )
    text = replace_once(
        text,
        '    path: runs/park3_ofaligned_2026-10-28/snap_T879.yaml',
        f'    path: runs/park3_modelterm_probe_2026-10-28/snap_{tag}.yaml',
    )
    for old, new in edits:
        if old not in text:
            raise ValueError(f'leg {tag}: {old!r} is not in the base config')
        text = text.replace(old, new)
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    config = CONFIG_DIR / f'T879_{tag}.yaml'
    config.write_text(text, encoding='utf-8', newline='\n')
    return config


def pinned_source() -> Path:
    """Reuse the commit-pinned tree already verified for the aligned runs."""
    isolated = ROOT / '_tmp/wstmp/park3_ofaligned_source_28a670f3'
    cli = isolated / 'src/cli.py'
    if cli.is_file():
        return isolated / 'src'
    isolated.mkdir(parents=True, exist_ok=True)
    archive = isolated / 'source.zip'
    subprocess.run(['git', 'archive', '--format=zip', f'--output={archive}', REV, 'src'],
                   cwd=ROOT, check=True)
    import zipfile
    with zipfile.ZipFile(archive) as source:
        source.extractall(isolated)
    return isolated / 'src'


def main() -> None:
    only = set(sys.argv[1:])
    CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    src = pinned_source()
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
    manifest = {'source_commit': REV, 'end_time_s': END_TIME,
                'ckpt_interval_s': CKPT_INTERVAL, 'sample_interval_s': SAMPLE_INTERVAL, 'legs': {}}
    for tag, purpose, edits in LEGS:
        if only and tag not in only:
            continue
        config = build_config(tag, edits)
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

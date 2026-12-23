"""Run retained alignment inputs against an isolated, commit-pinned source tree.

Role:
    Prevent concurrent repository merges from changing later serial legs.
Callers:
    Invoked directly with the repository virtualenv Python.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests/docs/experiments/park3_ofaligned_2026-10-28'
REV = '28a670f3'


def main():
    sys.path.insert(0, str(ROOT / 'scripts'))
    from workspace_tmp import scratch_dir

    isolated = scratch_dir('park3_ofaligned_source_28a670f3', fresh=False)
    archive = isolated / 'source.zip'
    subprocess.run(['git', 'archive', '--format=zip', f'--output={archive}', REV, 'src'], cwd=ROOT, check=True)
    with zipfile.ZipFile(archive) as source:
        source.extractall(isolated)
    files = {p.relative_to(isolated).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in (isolated / 'src').rglob('*.py')}
    (OUT / 'pinned_source.json').write_text(json.dumps({'commit': REV, 'files': files}, indent=2), encoding='utf-8')
    env = dict(os.environ, PYTHONPATH=str(isolated / 'src'), PYTHONIOENCODING='utf-8', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1', TI_CPU_MULTI_THREAD='0', TI_CPU_MAX_NUM_THREADS='1')
    for temp in (831, 783, 736, 688, 633):
        config = ROOT / f'configs/park3_ofaligned_2026-10-28/T{temp}.yaml'
        result_path = OUT / f'T{temp}_exit.json'
        if result_path.exists() and json.loads(result_path.read_text(encoding='utf-8'))['returncode'] == 0:
            continue
        record = {'T': temp, 'source_commit': REV, 'config_sha256': hashlib.sha256(config.read_bytes()).hexdigest(), 'started_local': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
        (OUT / f'T{temp}_start.json').write_text(json.dumps(record, indent=2), encoding='utf-8')
        start = time.time()
        with (OUT / f'T{temp}.log').open('w', encoding='utf-8') as log:
            result = subprocess.run([sys.executable, '-u', '-X', 'utf8', str(isolated / 'src/cli.py'), '-c', str(config)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, encoding='utf-8')
        record.update(returncode=result.returncode, wall_seconds=time.time() - start)
        result_path.write_text(json.dumps(record, indent=2), encoding='utf-8')
        print(json.dumps(record), flush=True)
        if result.returncode:
            raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()

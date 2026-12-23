"""Run one supplementary case from the multiphysics repo checkout.

The repo's console entry point (``lbm.exe``) imports the older ``D:\\yzs\\lbm``
checkout, so the source tree is put on sys.path explicitly here.
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402

if __name__ == "__main__":
    sys.argv = ["lbm", "-c", sys.argv[1]]
    sys.exit(cli.run())

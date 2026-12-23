"""Opt-in AB ping-pong switch (``LBM_AB_PINGPONG=1``).

Role:
    Single source of truth for whether the 2D AB step alternates its two
    population buffers instead of copying the streamed buffer back.
Callers:
    src/LBM/LBM2D/_flow.py (``_ab_pingpong_active``)
"""

import os

#: Read once at import: the step structure is fixed for the life of a process.
PINGPONG_ENABLED = os.environ.get("LBM_AB_PINGPONG", "0") == "1"

#: Test-only: keep the split macro kernels but pin the copy-mode buffer order,
#: so an A/B can compare the two arms with identical codegen.
FORCE_COPY = os.environ.get("LBM_AB_PINGPONG_COPY", "0") == "1"

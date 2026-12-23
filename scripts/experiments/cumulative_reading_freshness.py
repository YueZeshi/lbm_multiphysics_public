"""Guard that each cumulative GPU speedup still describes its format's kernel tree.

Role:
    Each cumulative A/B JSON records an ``after_ref`` (the tree whose kernels
    were timed). A wall-clock reading is only meaningful for a tree whose
    kernels have not changed since. This tool recomputes, from git, whether
    the after_ref is an ancestor of HEAD and whether any *format-relevant*
    source file changed after it. Pure stdlib + git; no Taichi, no GPU.

Callers:
    tests/misc/test_cumulative_reading_freshness.py;
    docs/dev/gpu-optimization-iteration-guide.md (§4.12 readout).

Why:
    R69/R72 require a reading to name the tree it was taken on, and forbid
    citing a historical number as a current fact. The readout reports the
    three cumulative gains as TRUSTED/RESOLVED, but if a later kernel edit
    lands, those numbers silently stop describing HEAD -- a reader would
    credit 1.23x to a tree that was never measured.

    Relevance is per format: an ax-only edit (LBM_ax/, util/ax_swap_fold.py)
    does not invalidate a 2D or 3D reading. The 3D cumulative after_ref
    predates the ax swap-fold default commit -- a naive "any src change"
    check would falsely mark 3D stale. Only changes to the measured format's
    own directory or to shared (non-format-specific) source count.
"""
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]

READINGS = {
    "2d": "tests/docs/experiments/gpu_cumulative_head_current_2026-12-07.json",
    "3d": "tests/docs/experiments/gpu_3d_cumulative_base_to_head_2026-12-07.json",
    "ax": "tests/docs/experiments/gpu_ax_cumulative_fresh_head_2026-12-07.json",
}

FMT_DIR = {"2d": "src/LBM/LBM2D/", "3d": "src/LBM/LBM3D/", "ax": "src/LBM/LBM_ax/"}
# ax-only sources: ignored for 2d/3d relevance, relevant for ax.
AX_ONLY = ("src/LBM/LBM_ax/", "src/LBM/util/ax_")


def _git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True,
                          text=True, encoding="utf-8")


def is_ancestor(older, newer="HEAD"):
    return _git("merge-base", "--is-ancestor", older, newer).returncode == 0


def changed_src_files_since(ref, head="HEAD"):
    r = _git("diff", "--name-only", f"{ref}..{head}", "--", "src/")
    return [ln for ln in r.stdout.splitlines() if ln.strip()]


def relevant_changes(files, fmt):
    """Filter changed src files to those that can affect the measured format."""
    out = []
    for f in files:
        f = f.replace("\\", "/")
        if fmt == "ax":
            # ax uses its own dir plus shared util/common/config/run; everything
            # under src is potentially relevant except nothing is excluded.
            out.append(f)
        else:
            # 2d/3d: their own dir + shared code; ignore ax-only sources.
            if any(f.startswith(p) for p in AX_ONLY):
                continue
            out.append(f)
    return out


def check(readings=None, head="HEAD"):
    readings = readings if readings is not None else READINGS
    items = {}
    for fmt, rel in readings.items():
        p = REPO / rel
        if not p.exists():
            items[fmt] = {"fresh": False, "reason": f"missing evidence file {rel}"}
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        ref = d.get("after_ref", "")
        anc = is_ancestor(ref, head) if ref else False
        rel_changes = relevant_changes(changed_src_files_since(ref, head), fmt) if anc else []
        items[fmt] = {
            "after_ref": ref,
            "ancestor_of_head": anc,
            "relevant_src_changes": rel_changes,
            "fresh": anc and not rel_changes,
            "reason": ("ok" if anc and not rel_changes else
                       "not an ancestor of HEAD" if not anc else
                       f"{len(rel_changes)} format-relevant src file(s) changed "
                       f"since the timed tree"),
        }
    all_fresh = all(v["fresh"] for v in items.values())
    return {
        "kind": "cumulative_reading_freshness",
        "head": _git("rev-parse", "--short", head).stdout.strip(),
        "items": items,
        "verdict": ("FRESH" if all_fresh else "STALE_KERNEL_TREE"),
        "note": ("A cumulative speedup is only creditable to a tree whose "
                 "format-relevant kernels are unchanged since after_ref. STALE "
                 "means the A/B must be rerun and after_ref updated before the "
                 "readout claims the gain. ax-only edits do not invalidate 2d/3d."),
    }


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))

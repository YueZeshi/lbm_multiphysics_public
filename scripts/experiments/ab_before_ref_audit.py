"""Audit that a queued GPU A/B before-ref is the direct parent of its fold.

Role:
    Confirms a long-wait A/B actually isolates one landed kernel fold, so a
    stale/edited before-ref cannot silently turn a 72 h measurement into a
    vacuous or noise reading (R62/R68/R70). Pure git + stdlib: no Taichi import,
    no GPU context, safe to run beside a foreign CUDA long-run.
Callers:
    tests/misc/test_ab_before_refs_isolated.py
    docs/dev/gpu-optimization-iteration-guide.md (pending GPU readings)
"""
import argparse
import json
import pathlib
import subprocess

REPO = pathlib.Path(__file__).resolve().parents[2]


def git(*args):
    r = subprocess.run(
        ["git", *args], cwd=str(REPO), capture_output=True, text=True,
        encoding="utf-8", errors="replace",
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r.stdout.strip()


def check(before_ref, fold_ref, subject_marker):
    """A before-ref is isolated iff it is the fold's parent and the fold's
    subject still names the expected change (guards against a stale literal).
    """
    before = git("rev-parse", before_ref)
    fold = git("rev-parse", fold_ref)
    parent = git("rev-parse", f"{fold_ref}^")
    subj = git("log", "-1", "--format=%s", fold_ref)
    is_parent = before == parent
    subject_ok = subject_marker.lower() in subj.lower()
    return {
        "before_ref": before_ref,
        "before_commit": before,
        "fold_ref": fold_ref,
        "fold_commit": fold,
        "fold_parent": parent,
        "fold_subject": subj,
        "before_is_fold_parent": is_parent,
        "subject_matches_fold": subject_ok,
        "isolated": bool(is_parent and subject_ok),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--before", required=True)
    ap.add_argument("--fold", required=True)
    ap.add_argument("--subject", required=True)
    ap.add_argument("--out")
    args = ap.parse_args()
    report = check(args.before, args.fold, args.subject)
    if args.out:
        pathlib.Path(args.out).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"isolated": report["isolated"],
                      "before": report["before_commit"][:10],
                      "parent": report["fold_parent"][:10]}))
    return 0 if report["isolated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

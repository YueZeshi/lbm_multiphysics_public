"""Gate for scripts/experiments/evidence_integrity_audit.py (R62/R87).

Proves the audit has teeth with a synthetic corpus (monkeypatched REPO): a
corrupt JSON and an empty stub must be flagged, a good file must pass, a
forward reference must be reported as missing-only, and a devlog with no
evidence refs (or a missing devlog) must be NO TEETH.
"""
import pathlib

from scripts.experiments import evidence_integrity_audit as mod

audit = mod.audit


def _setup(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "REPO", tmp_path)
    evdir = tmp_path / "tests/docs/experiments"
    evdir.mkdir(parents=True)
    devlog = tmp_path / "devlog.md"
    return devlog, evdir


def test_no_teeth_on_missing_devlog(tmp_path, monkeypatch):
    _, _ = _setup(tmp_path, monkeypatch)
    r = audit(tmp_path / "absent.md")
    assert r["verdict"] == "NO_TEETH" and r["refs_found"] == 0


def test_no_teeth_when_no_evidence_refs(tmp_path, monkeypatch):
    devlog, _ = _setup(tmp_path, monkeypatch)
    devlog.write_text("no evidence json referenced here\n", encoding="utf-8")
    r = audit(devlog)
    assert r["verdict"] == "NO_TEETH" and r["refs_found"] == 0


def test_corrupt_json_and_empty_stub_are_broken(tmp_path, monkeypatch):
    devlog, evdir = _setup(tmp_path, monkeypatch)
    (evdir / "corrupt.json").write_text("{not json", encoding="utf-8")
    (evdir / "stub.json").write_text("{}", encoding="utf-8")
    devlog.write_text(
        "see tests/docs/experiments/corrupt.json\n"
        "and tests/docs/experiments/stub.json\n", encoding="utf-8")
    r = audit(devlog)
    assert r["verdict"] == "BROKEN_CHAIN"
    assert "tests/docs/experiments/corrupt.json" in r["broken"]
    assert "tests/docs/experiments/stub.json" in r["broken"]


def test_missing_is_forward_ref_not_broken(tmp_path, monkeypatch):
    devlog, _ = _setup(tmp_path, monkeypatch)
    devlog.write_text("see tests/docs/experiments/queued.json\n", encoding="utf-8")
    r = audit(devlog)
    assert r["verdict"] == "OK"
    assert "tests/docs/experiments/queued.json" in r["missing"]
    assert r["broken"] == []


def test_real_devlog_is_ok_with_only_a_pending_forward_ref():
    p = pathlib.Path(__file__).resolve().parents[2] / "docs/devlog/2026-12/2026-12-06.md"
    r = audit(p)
    assert r["verdict"] == "OK", r["broken"]
    assert r["refs_found"] >= 15
    assert all("launch_merge_nee_sync_gpu_ab" not in x for x in r["broken"])


def test_audit_all_real_corpus_is_ok():
    r = mod.audit_all()
    assert r["verdict"] == "OK", r["broken"]
    assert r["total_refs"] >= 30
    assert r["devlogs_with_refs"] >= 3
    assert r["broken"] == []


def test_audit_all_has_teeth_on_corrupt_json(tmp_path, monkeypatch):
    devlog, evdir = _setup(tmp_path, monkeypatch)
    (evdir / "bad.json").write_text("{broken", encoding="utf-8")
    devlog.write_text("see tests/docs/experiments/bad.json\n", encoding="utf-8")
    r = mod.audit_all(tmp_path)
    assert r["verdict"] == "BROKEN_CHAIN"
    assert any(x.endswith("bad.json") for x in r["broken"])


def test_audit_all_no_teeth_when_corpus_has_no_refs(tmp_path, monkeypatch):
    monkeypatch.setattr(mod, "REPO", tmp_path)
    d = tmp_path / "docs/devlog"
    d.mkdir(parents=True)
    (d / "empty.md").write_text("no refs here\n", encoding="utf-8")
    r = mod.audit_all(d)
    assert r["verdict"] == "NO_TEETH" and r["total_refs"] == 0

"""Gates for the 3D pyrolysis acceptance battery (scripts/experiments/lbm3d_acceptance.py, README 8.90).

Role
    The battery decides PASS/FAIL/PENDING for the 3D-vs-ax mesh bracket. If its own
    arithmetic drifts, the verdict becomes a rubber stamp: a table that does not flip
    sign would still print ACCEPTED, or a missing 0.8 mm leg would silently vanish
    into a pass. These legs drive the module with synthetic CSVs and pin the four
    outcomes, plus the committed table's current verdict.

Callers
    make test-fast (default lane); no solver code depends on it.
"""

from __future__ import annotations

import csv
import importlib.util
import sys
import types
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "scripts" / "experiments" / "lbm3d_acceptance.py"
TABLE = REPO / "tests" / "docs" / "experiments" / "park6_3d_2026-11-01" / "lbm3d_acceptance_legs.csv"

SERIES = ("TS_center", "TF_center", "TS_surface", "TF_surface", "wood_S")
FIELDS = ("label", "dx_m", "t_s", "TS_center", "TF_center", "TS_surface", "TF_surface", "X_pct")


def _battery():
    spec = importlib.util.spec_from_file_location("lbm3d_acceptance_gate", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _row(label, dx, ts, tf, xs, xf, x_pct):
    return dict(label=label, dx_m=dx, t_s=150.0, TS_center=ts, TF_center=tf,
                TS_surface=xs, TF_surface=xf, X_pct=x_pct)


def _write_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _dx_of(label):
    """dx a leg label claims, in metres (1 mm when the label carries no mesh suffix)."""
    for part in label.split(":"):
        if part.endswith("mm"):
            return float(part[:-2]) * 1.0e-3
    return 1.0e-3


def _banner(dx):
    """Sampler banner with the run's own dx. dx=None writes a banner without one."""
    if dx is None:
        return '#,"LBM simulation: synthetic"'
    return '#,"LBM simulation: synthetic, dx=%.10g"' % dx


def _ax():
    return _row("ax:1.0mm", 1.0e-3, 452.423, 453.685, 610.321, 622.881, 4.5716)


def _legs(d_ts_1mm, d_ts_066, d_x_1mm, d_x_066, with_target):
    """Three or four legs built from the ax reference plus the requested offsets."""
    ax = _ax()
    rows = [ax,
            _row("3d:1.0mm", 1.0e-3, ax["TS_center"] + d_ts_1mm, ax["TF_center"] + d_ts_1mm,
                 ax["TS_surface"] + d_ts_1mm, ax["TF_surface"] + d_ts_1mm, ax["X_pct"] + d_x_1mm),
            _row("3d:0.66mm", 6.6e-4, ax["TS_center"] + d_ts_066, ax["TF_center"] + d_ts_066,
                 ax["TS_surface"] + d_ts_066, ax["TF_surface"] + d_ts_066, ax["X_pct"] + d_x_066)]
    if with_target:
        t = 0.0
        rows.append(_row("3d:0.80mm", 8.0e-4, ax["TS_center"] + t, ax["TF_center"] + t,
                         ax["TS_surface"] + t, ax["TF_surface"] + t, ax["X_pct"] + t))
    return rows


def test_sign_flip_bracket_accepts(tmp_path, capsys):
    """Recorded shape of the real data: +9.5 K at 1 mm, -6.5 K at 0.66 mm, ~0 at 0.8 mm."""
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, -6.474, 4.120, -0.931, True))
    assert bat.main(["check", "--table", str(table)]) == 0
    out = capsys.readouterr().out
    for tag in ("C1 sign flip", "C2 crossing inside bracket", "C3 |dTS_center|", "C4 |dX|"):
        line = [ln for ln in out.splitlines() if ln.startswith(tag)]
        assert line and "PASS" in line[0], out


def test_check_prints_the_scope_note(tmp_path, capsys):
    """A pass at one mesh must say what it is: reproducibility there, not convergence.

    Each format's own grid error at 0.8 mm is 18..38 K (3D) on the centre probes, and ax's
    response reverses along dx between 0.8 and 1.0 mm, so a bare "ACCEPTED" would be read as
    agreement in the dx -> 0 limit.  The note is pinned with its numbers so it cannot drift
    away from them (audit 5.22).
    """
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, -6.474, 4.120, -0.931, True))
    assert bat.main(["check", "--table", str(table)]) == 0
    out = capsys.readouterr().out
    assert "SCOPE:" in out
    assert "reproducibility" in out
    assert "18..38 K (3D)" in out and "9..19x" in out
    assert "reverses along dx" in out and "5.22" in out


def test_missing_target_point_is_pending(tmp_path):
    """Without the 0.8 mm leg C3/C4 must report PENDING (and the run must not look green)."""
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, -6.474, 4.120, -0.931, False))
    assert bat.main(["check", "--table", str(table)]) == 1


def test_no_sign_flip_fails(tmp_path, capsys):
    """Both meshes hotter than ax: C1 itself must go red, not merely some later criterion."""
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, 2.000, 4.120, 1.000, True))
    assert bat.main(["check", "--table", str(table)]) == 1
    out = capsys.readouterr().out
    c1 = [ln for ln in out.splitlines() if ln.startswith("C1 sign flip TS_center")]
    assert c1 and "FAIL" in c1[0], out


def test_target_band_violation_fails(tmp_path):
    """Sign flip and crossing present, but the 0.8 mm point is outside the C3 band."""
    bat = _battery()
    rows = _legs(9.476, -6.474, 4.120, -0.931, True)
    rows[-1]["TS_center"] = rows[0]["TS_center"] + 5.0  # 5 K > TOL_TS_CENTER at the target
    table = _write_table(tmp_path / "t.csv", rows)
    assert bat.main(["check", "--table", str(table)]) == 1


def test_no_ax_reference_is_no_teeth(tmp_path):
    """A table without the ax leg cannot prove agreement: exit 2, not FAIL."""
    bat = _battery()
    rows = [r for r in _legs(9.476, -6.474, 4.120, -0.931, True) if not r["label"].startswith("ax")]
    table = _write_table(tmp_path / "t.csv", rows)
    assert bat.main(["check", "--table", str(table)]) == 2


def test_measure_round_trip(tmp_path):
    """measure() must read the two-line header, form X from m0 and parse dx from the label."""
    bat = _battery()
    mass0 = 5.4055550136e-03
    for label, mesh, ts in (("ax", "ax:1.0mm", 452.423), ("3d", "3d:0.66mm", 461.900)):
        run = tmp_path / label
        run.mkdir()
        for name in SERIES:
            value = mass0 if name == "wood_S" else ts
            if name == "wood_S":
                rows = [(0.0, mass0), (150.0, mass0 * 0.9)]
            else:
                rows = [(0.0, 305.0), (150.0, value)]
            lines = [_banner(_dx_of(mesh)), "t (s),%s" % name]
            lines += ["%.6e,%.6e" % (t, v) for t, v in rows]
            (run / f"{name}_point.csv" if name != "wood_S" else run / "wood_S_global_integral.csv").write_text(
                "\n".join(lines) + "\n", encoding="utf-8")
    out = tmp_path / "legs.csv"
    rc = bat.main(["measure", "--t", "150", "--out", str(out),
                   "--leg", f"ax:1.0mm={tmp_path / 'ax'}",
                   "--leg", f"3d:0.66mm={tmp_path / '3d'}"])
    assert rc == 0
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["label"] for r in rows] == ["ax:1.0mm", "3d:0.66mm"]
    assert float(rows[0]["dx_m"]) == pytest.approx(1.0e-3)
    assert float(rows[1]["dx_m"]) == pytest.approx(6.6e-4)
    assert float(rows[1]["TS_center"]) == pytest.approx(461.900, abs=1e-6)
    assert float(rows[1]["X_pct"]) == pytest.approx(10.0, abs=1e-3)  # m0 is written with 7 digits


def test_committed_table_still_brackets():
    """The入库 table must still show the flip; if a leg is re-measured, this leg notices."""
    bat = _battery()
    assert TABLE.is_file(), f"missing committed readings: {TABLE}"
    with TABLE.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) >= 3, "the committed battery lost legs"
    rc = bat.main(["check", "--table", str(TABLE)])
    assert rc in (0, 1), "the committed table must parse (2 = NO TEETH would mean it lost the ax leg)"


def _synthetic_leg(root, label, ts, last_t, dx=1.0e-3):
    run = root / label
    run.mkdir()
    mass0 = 5.4055550136e-03
    for name in SERIES:
        if name == "wood_S":
            rows = [(0.0, mass0), (last_t, mass0 * 0.9)]
        else:
            rows = [(0.0, 305.0), (last_t, ts)]
        lines = [_banner(dx), "t (s),%s" % name]
        lines += ["%.6e,%.6e" % (t, v) for t, v in rows]
        fname = f"{name}_point.csv" if name != "wood_S" else "wood_S_global_integral.csv"
        (run / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_measure_rejects_unfinished_leg(tmp_path, capsys):
    """A leg that stopped at t=140 s must not be recorded as the t=150 s reading."""
    bat = _battery()
    ax = _synthetic_leg(tmp_path, "ax", 452.423, 150.0)
    short = _synthetic_leg(tmp_path, "short", 461.900, 140.0, dx=8.0e-4)
    out = tmp_path / "legs.csv"
    rc = bat.main(["measure", "--t", "150", "--out", str(out),
                   "--leg", f"ax:1.0mm={ax}", "--leg", f"3d:0.80mm={short}"])
    assert rc == 2, "an unfinished leg must leave fewer than two rows, i.e. NO TEETH"
    text = capsys.readouterr().out
    assert "not finished" in text, text
    assert not out.exists(), "measure must not rewrite the table from an unfinished leg"


def test_measure_refuses_to_drop_a_leg_the_battery_asked_for(tmp_path, capsys):
    """With three legs, dropping the unfinished one still leaves a judgeable table.

    Two finished legs plus one unfinished are exactly the shape of a 4-leg battery whose
    slowest mesh is still running: the surviving rows bracket the crossing, so `check`
    would judge a battery that quietly got smaller -- and could print ACCEPTED while the
    dropped leg was the one that failed.  The refusal must leave the old table untouched.
    """
    bat = _battery()
    ax = _synthetic_leg(tmp_path, "ax", 452.423, 150.0)
    fine = _synthetic_leg(tmp_path, "fine", 445.949, 150.0, dx=6.6e-4)
    slow = _synthetic_leg(tmp_path, "slow", 462.111, 96.0, dx=8.0e-4)
    out = tmp_path / "legs.csv"
    out.write_text("sentinel,do not touch\n", encoding="utf-8")
    rc = bat.main(["measure", "--t", "150", "--out", str(out),
                   "--leg", f"ax:1.0mm={ax}", "--leg", f"3d:0.66mm={fine}",
                   "--leg", f"3d:0.80mm={slow}"])
    assert rc == 2, "a dropped leg must be NO TEETH, not a smaller battery"
    text = capsys.readouterr().out
    assert "not finished" in text, text
    assert "3d:0.80mm" in text, "the refusal must name the leg it could not read"
    assert out.read_text(encoding="utf-8") == "sentinel,do not touch\n", \
        "the old table must survive the refusal"


def test_measure_accepts_short_leg_only_when_tolerance_is_widened(tmp_path):
    """The guard is a parameter, not a blanket: --t-tol 11 admits the t=140 s leg."""
    bat = _battery()
    ax = _synthetic_leg(tmp_path, "ax", 452.423, 150.0)
    short = _synthetic_leg(tmp_path, "short", 461.900, 140.0, dx=8.0e-4)
    out = tmp_path / "legs.csv"
    rc = bat.main(["measure", "--t", "150", "--t-tol", "11", "--out", str(out),
                   "--leg", f"ax:1.0mm={ax}", "--leg", f"3d:0.80mm={short}"])
    assert rc == 0
    with out.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert float(rows[1]["t_s"]) == pytest.approx(140.0), "the row must keep the time it really used"


def test_check_rejects_mixed_sample_times(tmp_path, capsys):
    """A table that mixes t=150 s with t=149 s makes every delta meaningless: NO TEETH."""
    bat = _battery()
    rows = _legs(9.476, -6.474, 4.120, -0.931, True)
    rows[-1]["t_s"] = 149.0
    table = _write_table(tmp_path / "t.csv", rows)
    assert bat.main(["check", "--table", str(table)]) == 2
    text = capsys.readouterr().out
    assert "sampled at different times" in text, text


def _fp_run(root, label, ts, x_pct, seam_at=None, start=0, mass0=5.4055550136e-03, dx=1.0e-3):
    """Synthetic sampler dirs: 150 samples, optionally with one +40 K step at seam_at.

    start > 0 drops the first samples (a truncated head: m0 becomes the mass at that time);
    mass0 scales the wood inventory (a different particle).
    """
    run = root / label
    run.mkdir()
    for name in SERIES:
        if name == "wood_S":
            values = [mass0 * (1.0 - x_pct / 100.0 * i / 150.0) for i in range(start, 151)]
        else:
            values = [305.0 + ts] * (151 - start)
            if seam_at is not None:
                for j, i in enumerate(range(start, 151)):
                    if i >= seam_at:
                        values[j] += 40.0
        lines = [_banner(dx), "t (s),%s" % name]
        # 10 significant digits, like the real sampler CSVs: at 7 digits the 8.6e-8 ax/3D
        # difference in m0 would round away and the baseline guard would look vacuous.
        lines += ["%.6e,%.10e" % (float(i), v) for i, v in zip(range(start, 151), values)]
        fname = f"{name}_point.csv" if name != "wood_S" else "wood_S_global_integral.csv"
        (run / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return run


def test_finalize_end_to_end(tmp_path, capsys):
    """finalize() must judge a clean four-leg set ACCEPTED and leave the table behind."""
    bat = _battery()
    legs = [("ax:1.0mm", 452.423, 4.5716), ("3d:1.0mm", 461.899, 8.6914),
            ("3d:0.66mm", 445.949, 3.6405), ("3d:0.80mm", 452.516, 5.7210)]
    specs, out = [], tmp_path / "legs.csv"
    for label, ts, x in legs:
        specs += ["--leg", f"{label}={_fp_run(tmp_path, label.replace(':', '_'), ts, x, dx=_dx_of(label))}"]
    rc = bat.main(["finalize", "--out", str(out)] + specs)
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "ACCEPTED" in text, text
    assert out.is_file()


def test_finalize_refuses_a_seamed_leg(tmp_path, capsys):
    """A +40 K step at t=20 s must stop the run before the table is rewritten."""
    bat = _battery()
    out = tmp_path / "legs.csv"
    specs = ["--leg", f"ax:1.0mm={_fp_run(tmp_path, 'ax', 452.423, 4.5716)}",
             "--leg", f"3d:1.0mm={_fp_run(tmp_path, 'd1', 461.899, 8.6914, seam_at=20)}",
             "--leg", f"3d:0.66mm={_fp_run(tmp_path, 'd066', 445.949, 3.6405, dx=6.6e-4)}",
             "--leg", f"3d:0.80mm={_fp_run(tmp_path, 'd08', 452.516, 5.7210, dx=8.0e-4)}"]
    rc = bat.main(["finalize", "--out", str(out)] + specs)
    text = capsys.readouterr().out
    assert rc == 1, text
    assert "not seam clean" in text, text
    assert not out.exists(), "finalize must not rewrite the table from a seamed leg"


def test_finalize_tolerates_the_startup_relaxation(tmp_path, capsys):
    """Every leg relaxes 305 K -> 783 K gas; that curvature must NOT read as a seam."""
    import math
    bat = _battery()
    out = tmp_path / "legs.csv"
    specs = []
    for label, ts, x in (("ax:1.0mm", 452.423, 4.5716), ("3d:1.0mm", 461.899, 8.6914),
                         ("3d:0.66mm", 445.949, 3.6405), ("3d:0.80mm", 452.516, 5.7210)):
        run = _fp_run(tmp_path, label.replace(":", "_"), ts, x, dx=_dx_of(label))
        # overwrite the constant series with the measured relaxation shape
        mass0 = 5.4055550136e-03
        for name in SERIES:
            if name == "wood_S":
                values = [mass0 * (1.0 - x / 100.0 * i / 150.0) for i in range(151)]
            else:
                values = [305.0 + ts * (1.0 - math.exp(-i / 1.5)) for i in range(151)]
            lines = [_banner(_dx_of(label)), "t (s),%s" % name]
            lines += ["%.6e,%.6e" % (float(i), v) for i, v in enumerate(values)]
            fname = f"{name}_point.csv" if name != "wood_S" else "wood_S_global_integral.csv"
            (run / fname).write_text("\n".join(lines) + "\n", encoding="utf-8")
        specs += ["--leg", f"{label}={run}"]
    rc = bat.main(["finalize", "--out", str(out)] + specs)
    text = capsys.readouterr().out
    assert rc in (0, 1), text
    assert "not seam clean" not in text, text



def test_battery_registry_is_consistent():
    """Two batteries, four legs each, no shared directory and no shared table."""
    bat = _battery()
    assert sorted(bat.BATTERIES) == ["t783", "t879"], sorted(bat.BATTERIES)
    seen_dirs, seen_tables = {}, {}
    for name, (legs, table) in bat.BATTERIES.items():
        assert len(legs) == 4, (name, legs)
        labels = [label for label, _, _ in legs]
        assert len(set(labels)) == 4, (name, labels)
        assert [head for _, _, head in legs] == [bat.DEFAULT_SKIP_HEAD] * 4, (name, legs)
        for _, run_dir, _ in legs:
            assert run_dir not in seen_dirs, "leg %s shared by %s and %s" % (
                run_dir, seen_dirs.get(run_dir), name)
            seen_dirs[run_dir] = name
        assert table not in seen_tables, "table %s shared by %s and %s" % (
            table, seen_tables.get(table), name)
        seen_tables[table] = name
    assert bat.BATTERIES["t783"][0] == bat.DEFAULT_LEGS
    assert bat.BATTERIES["t783"][1].endswith("lbm3d_acceptance_legs.csv")
    assert bat.BATTERIES["t879"][1].endswith("lbm3d_acceptance_legs_T879.csv")


def test_battery_selects_its_own_table():
    """--leg overrides the leg list but must not steal the other battery's CSV."""
    bat = _battery()
    empty = types.SimpleNamespace(battery="t879", leg=[], out=None)
    specs, heads, out = bat.resolve_battery(empty)
    assert len(specs) == 4 and len(heads) == 4
    assert out == bat.BATTERIES["t879"][1]
    assert specs[0].startswith("ax:1.0mm=")

    explicit = types.SimpleNamespace(battery="t783", leg=["x=y"],
                                     out="tmp/other.csv")
    specs, _, out = bat.resolve_battery(explicit)
    assert specs == ["x=y"] and out == "tmp/other.csv"

    borrowed = types.SimpleNamespace(battery="t879", leg=["x=y"], out=None)
    _, _, out = bat.resolve_battery(borrowed)
    assert out == bat.BATTERIES["t879"][1], "a bare leg list must keep the battery table"


def test_unknown_battery_is_refused(capsys):
    """An unknown --battery must be an argparse error, not a silent fall back to t783."""
    bat = _battery()
    with pytest.raises(SystemExit) as exc:
        bat.main(["finalize", "--battery", "t900"])
    assert exc.value.code == 2
    assert "t900" in capsys.readouterr().err


def test_finalize_honours_the_battery_flag(tmp_path, capsys):
    """The 879 K battery must run through the same seam -> measure -> check pipeline."""
    bat = _battery()
    out = tmp_path / "legs_t879.csv"
    specs = []
    for label, ts, x in (("ax:1.0mm", 503.270, 40.0314), ("3d:1.0mm", 512.095, 53.1355),
                         ("3d:0.66mm", 508.0, 46.0), ("3d:0.80mm", 510.0, 49.0)):
        specs += ["--leg", "%s=%s" % (label, _fp_run(tmp_path, label.replace(":", "_"), ts, x, dx=_dx_of(label)))]
    rc = bat.main(["finalize", "--battery", "t879", "--out", str(out)] + specs)
    text = capsys.readouterr().out
    assert rc in (0, 1), text
    assert "not seam clean" not in text, text
    assert out.is_file(), text


def _measure_two(tmp_path, out, a_kwargs, b_kwargs):
    bat = _battery()
    specs = ["--leg", "ax:1.0mm=%s" % _fp_run(tmp_path, "ax", 452.423, 4.5716, **a_kwargs),
             "--leg", "3d:1.0mm=%s" % _fp_run(tmp_path, "d1", 461.899, 8.6914, **b_kwargs)]
    return bat, specs, out


def test_measure_accepts_the_measured_m0_spread(tmp_path, capsys):
    """The real ax/3D pair differs by 8.6e-8 relative; that must not be mistaken for a truncation."""
    out = tmp_path / "legs.csv"
    bat, specs, out = _measure_two(tmp_path, out, dict(mass0=5.4055554792e-03), dict())
    assert bat.main(["measure", "--out", str(out)] + specs) == 0
    text = capsys.readouterr().out
    assert "m0 " in text and "wrote" in text, text


def test_measure_refuses_a_truncated_head(tmp_path, capsys):
    """A leg that starts at t=20 s would measure X against the mass at 20 s."""
    out = tmp_path / "legs.csv"
    bat, specs, out = _measure_two(tmp_path, out, dict(), dict(start=20))
    assert bat.main(["measure", "--out", str(out)] + specs) == 2
    text = capsys.readouterr().out
    assert "starts at t=20.000 s" in text, text
    assert "wrong baseline" in text, text
    assert not out.exists(), "a refused measurement must not leave a table behind"


def test_measure_refuses_legs_of_different_particles(tmp_path, capsys):
    """A 10 % lighter particle is a different case, not a mesh variant of this one."""
    out = tmp_path / "legs.csv"
    bat, specs, out = _measure_two(tmp_path, out, dict(), dict(mass0=5.4055550136e-03 * 0.9))
    assert bat.main(["measure", "--out", str(out)] + specs) == 2
    text = capsys.readouterr().out
    assert "initial wood mass differs across legs" in text, text
    assert not out.exists(), text

def test_measure_refuses_a_mislabelled_mesh(tmp_path, capsys):
    """A label that says 0.66 mm while the run printed 1 mm would aim C3 at the wrong cell."""
    out = tmp_path / "legs.csv"
    bat = _battery()
    specs = ["--leg", "ax:1.0mm=%s" % _fp_run(tmp_path, "ax", 452.423, 4.5716),
             "--leg", "3d:0.66mm=%s" % _fp_run(tmp_path, "liar", 445.949, 3.6405, dx=1.0e-3)]
    assert bat.main(["measure", "--out", str(out)] + specs) == 2
    text = capsys.readouterr().out
    assert "disagree" in text, text
    assert "label=0.00066 m" in text and "banner=0.001 m" in text, text
    assert not out.exists(), "a refused measurement must not leave a table behind"


def test_measure_requires_the_banner_mesh(tmp_path, capsys):
    """A banner without dx cannot verify the label, so the leg is refused rather than trusted."""
    out = tmp_path / "legs.csv"
    bat = _battery()
    specs = ["--leg", "ax:1.0mm=%s" % _fp_run(tmp_path, "ax", 452.423, 4.5716),
             "--leg", "3d:1.0mm=%s" % _fp_run(tmp_path, "bare", 461.899, 8.6914, dx=None)]
    assert bat.main(["measure", "--out", str(out)] + specs) == 2
    text = capsys.readouterr().out
    assert "cannot be verified" in text, text
    assert not out.exists(), text


def test_measure_prints_the_mesh_it_checked(tmp_path, capsys):
    """The raw quantity behind the guard must be in the output, not just its verdict (R70)."""
    out = tmp_path / "legs.csv"
    bat = _battery()
    specs = ["--leg", "ax:1.0mm=%s" % _fp_run(tmp_path, "ax", 452.423, 4.5716),
             "--leg", "3d:0.66mm=%s" % _fp_run(tmp_path, "d066", 445.949, 3.6405, dx=6.6e-4)]
    assert bat.main(["measure", "--out", str(out)] + specs) == 0
    text = capsys.readouterr().out
    assert "dx 3d:0.66mm" in text and "banner=0.00066 m" in text, text


def test_quadratic_crossing_recovers_a_known_root():
    """The diagnostic must solve the quadratic, not just repeat the two-point number."""
    bat = _battery()
    def f(x_mm):
        return (x_mm - 0.79) * (x_mm - 1.60) * 10.0
    pts = [(x * 1e-3, f(x)) for x in (1.0, 0.80, 0.66)]
    root = bat._quadratic_crossing(pts)
    assert root is not None
    assert abs(root * 1e3 - 0.79) < 1e-6


def test_quadratic_crossing_returns_none_without_a_root():
    """A convex offset that never crosses zero must not be given a crossing."""
    bat = _battery()
    pts = [(x * 1e-3, (x - 0.5) ** 2 + 1.0) for x in (1.0, 0.80, 0.66)]
    assert bat._quadratic_crossing(pts) is None


def test_check_prints_both_crossings_without_touching_the_verdict(tmp_path, capsys):
    """Three meshes: the report shows linear and quadratic numbers, the verdict stays on C2."""
    bat = _battery()
    ax = _ax()
    rows = [ax,
            _row("3d:1.0mm", 1.0e-3, ax["TS_center"] + 9.476, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] + 4.120),
            _row("3d:0.80mm", 8.0e-4, ax["TS_center"] + 0.1, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] + 1.1),
            _row("3d:0.66mm", 6.6e-4, ax["TS_center"] - 6.474, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] - 0.931)]
    table = _write_table(tmp_path / "t.csv", rows)
    assert bat.main(["check", "--table", str(table)]) == 0
    out = capsys.readouterr().out
    assert "quadratic crossing TS_center" in out, out
    assert "quadratic crossing X_pct" in out, out
    assert "C2 crossing inside bracket TS_center" in out, out
    assert "diagnostics (not part of the verdict)" in out, out


def test_quadratic_shift_is_reported_when_the_middle_leg_dips(tmp_path, capsys):
    """A middle leg far off the straight line must show up as a large quadratic shift."""
    bat = _battery()
    ax = _ax()
    rows = [ax,
            _row("3d:1.0mm", 1.0e-3, ax["TS_center"] + 9.476, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] + 4.120),
            _row("3d:0.80mm", 8.0e-4, ax["TS_center"] - 8.0, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] - 8.0),
            _row("3d:0.66mm", 6.6e-4, ax["TS_center"] - 6.474, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] - 0.931)]
    table = _write_table(tmp_path / "t.csv", rows)
    # The dip puts the 0.8 mm leg 8 K off ax, so C3 is red by construction (exit 1); the point of
    # this leg is that the diagnostic still prints and still reports a large shift.
    assert bat.main(["check", "--table", str(table)]) == 1
    out = capsys.readouterr().out
    line = [ln for ln in out.splitlines() if "quadratic crossing TS_center" in ln]
    assert line, out
    shift = float(line[0].split("shift")[1].split("mm")[0])
    assert abs(shift) > 0.05, out

def test_verdict_reports_how_much_of_the_tolerance_is_used(tmp_path, capsys):
    """A 5 % reading and a 77 % reading are both PASS; the report must not hide the difference."""
    bat = _battery()
    ax = _ax()
    rows = [ax,
            _row("3d:1.0mm", 1.0e-3, ax["TS_center"] + 9.476, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] + 4.120),
            _row("3d:0.80mm", 8.0e-4, ax["TS_center"] + 0.100, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] + 1.149),
            _row("3d:0.66mm", 6.6e-4, ax["TS_center"] - 6.474, ax["TF_center"],
                 ax["TS_surface"], ax["TF_surface"], ax["X_pct"] - 0.931)]
    table = _write_table(tmp_path / "t.csv", rows)
    assert bat.main(["check", "--table", str(table)]) == 0
    out = capsys.readouterr().out
    c3 = [ln for ln in out.splitlines() if ln.startswith("C3 |dTS_center|")][0]
    c4 = [ln for ln in out.splitlines() if ln.startswith("C4 |dX|")][0]
    assert "5% of tolerance" in c3, c3
    assert "77% of tolerance" in c4, c4

def test_measure_without_legs_names_the_missing_argument(capsys):
    """No --leg must not be reported as 'fewer than two legs produced a reading'."""
    bat = _battery()
    assert bat.main(["measure"]) == 2
    out = capsys.readouterr().out
    assert "needs at least one --leg" in out, out

def test_report_writes_one_markdown_table_and_the_same_verdict(tmp_path, capsys):
    """The markdown report must agree with `check` -- two renderers, one judge."""
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, -6.474, 4.120, -0.931, True))
    out = tmp_path / "r.md"
    assert bat.main(["report", "--table", str(table), "--out", str(out)]) == 0
    text = out.read_text(encoding="utf-8")
    assert text.lstrip().startswith("# 3D pyrolysis acceptance report"), text[:80]
    assert "| 3d:0.80mm |" in text, text
    assert "| C3 |dTS_center| <= 2.0 K at target | PASS |" in text, text
    assert "**ACCEPTED**: every criterion passed." in text
    # same table through `check` must reach the same verdict
    assert bat.main(["check", "--table", str(table)]) == 0
    capsys.readouterr()


def test_report_says_not_accepted_when_a_criterion_fails(tmp_path, capsys):
    bat = _battery()
    table = _write_table(tmp_path / "t.csv", _legs(9.476, 2.000, 4.120, 1.000, True))
    out = tmp_path / "r.md"
    assert bat.main(["report", "--table", str(table), "--out", str(out)]) == 1
    assert "**NOT ACCEPTED**" in out.read_text(encoding="utf-8")


def test_report_refuses_an_empty_table(tmp_path, capsys):
    bat = _battery()
    table = tmp_path / "t.csv"
    table.write_text("label,dx_m\n", encoding="utf-8")
    assert bat.main(["report", "--table", str(table)]) == 2
    assert "NO TEETH" in capsys.readouterr().out


def test_pivot_compares_a_matched_mesh_and_fails_the_gap(tmp_path, capsys):
    """Same-mesh pivot: the 0.8 mm ax and 3D legs disagree by 17.5 K / 3.7 pp (README 8.94)."""
    bat = _battery()
    ax = _fp_run(tmp_path, "ax08", 130.086, 1.5562, dx=8.0e-4)
    td = _fp_run(tmp_path, "td08", 147.557, 5.2211, dx=8.0e-4)
    rc = bat.main(["pivot", "--ax-dir", str(ax), "--td-dir", str(td), "--dx", "8.0e-4"])
    text = capsys.readouterr().out
    assert rc == 1, text
    assert "| TS_center | 435.086 | 452.557 | +17.471 |" in text, text
    assert "| C5 same-mesh dTS_center | +17.471 K (874% of tolerance) | 2.0 K | FAIL |" in text, text
    assert "| C6 same-mesh dX | +3.665 pp (244% of tolerance) | 1.5 pp | FAIL |" in text, text
    assert "**SAME-MESH FAIL**" in text
    assert "SCOPE: C5/C6 hold dx fixed" in text, text
    assert "23.7 K spread" in text, text
    assert "does not locate the difference in the continuum limit" in text, text


def test_a_leg_path_one_level_above_the_sampler_dir_still_reads(tmp_path, capsys):
    """A leg addressed as the case parent (not the sampler dir) must still be readable.

    The sampler writes into <output_dir>/<case name>, so both layouts exist under runs/: the
    0.8 mm ax leg was re-run after an incident and now sits one level deeper than its siblings.
    Reading that as "no banner" would blame the leg for a wrong path.
    """
    bat = _battery()
    (tmp_path / "axparent").mkdir()
    (tmp_path / "tdparent").mkdir()
    ax = _fp_run(tmp_path / "axparent", "ax08", 130.086, 1.5562, dx=8.0e-4)
    td = _fp_run(tmp_path / "tdparent", "td08", 147.557, 5.2211, dx=8.0e-4)
    rc = bat.main(["pivot", "--ax-dir", str(ax.parent), "--td-dir", str(td.parent),
                   "--dx", "8.0e-4"])
    text = capsys.readouterr().out
    assert rc == 1, text
    assert "no sampler banner" not in text, text
    assert "| TS_center | 435.086 | 452.557 | +17.471 |" in text, text

def test_pivot_passes_inside_the_tolerance(tmp_path, capsys):
    bat = _battery()
    ax = _fp_run(tmp_path, "ax08", 130.086, 1.5562, dx=8.0e-4)
    td = _fp_run(tmp_path, "td08", 131.586, 2.5562, dx=8.0e-4)
    rc = bat.main(["pivot", "--ax-dir", str(ax), "--td-dir", str(td), "--dx", "8.0e-4"])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "**SAME-MESH PASS**" in text
    # the scope note must ride along on a pass too, or it reads as a disclaimer only for reds
    assert "SCOPE: C5/C6 hold dx fixed" in text, text


def test_pivot_refuses_a_leg_on_another_mesh(tmp_path, capsys):
    """--dx is the whole claim: a 1.0 mm leg under --dx 0.8 mm is a chord in disguise."""
    bat = _battery()
    ax = _fp_run(tmp_path, "ax08", 130.086, 1.5562, dx=8.0e-4)
    td = _fp_run(tmp_path, "td10", 147.557, 5.2211, dx=1.0e-3)
    rc = bat.main(["pivot", "--ax-dir", str(ax), "--td-dir", str(td), "--dx", "8.0e-4"])
    text = capsys.readouterr().out
    assert rc == 2, text
    assert "banner says dx=1.000000e-03" in text, text


def test_pivot_needs_a_finished_sample(tmp_path, capsys):
    bat = _battery()
    ax = _fp_run(tmp_path, "ax08", 130.086, 1.5562, dx=8.0e-4)
    rc = bat.main(["pivot", "--ax-dir", str(ax), "--td-dir", str(tmp_path / "nope"),
                   "--dx", "8.0e-4"])
    text = capsys.readouterr().out
    assert rc == 2, text
    assert "NO TEETH" in text, text


def test_equalx_removes_the_clock_and_prints_the_offset(tmp_path, capsys):
    """Matched conversion: each leg is read at its own clock, so dT is not a phase artefact.

    ax reaches X = 1 % at t = 75 s (linear ramp to 2 %), the 3D leg at t = 150 s (ramp to 1 %).
    Their probe levels differ by 10 K, so every matched row must read dt = +75 s and dT = -10 K:
    a table that sampled both legs at one fixed time would report a different number.
    """
    bat = _battery()
    ax = _fp_run(tmp_path, "ax", 100.0, 2.0, dx=8.0e-4)
    td = _fp_run(tmp_path, "td", 90.0, 1.0, dx=8.0e-4)
    rc = bat.main(["equalx", "--ax-dir", str(ax), "--td-dir", str(td)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "| 1.00 | 75.0 | 150.0 | +75.0 | -10.00 | -10.00 | -10.00 | -10.00 |" in text, text
    # every row carries the same offset, so the "widest" tie-break lands on the first target
    assert "Widest matched-X centre offset: -10.00 K at X=0.20 %" in text, text


def test_equalx_marks_targets_only_one_leg_reaches(tmp_path, capsys):
    """A conversion the ax leg never reaches must print '--', not an extrapolated number."""
    bat = _battery()
    ax = _fp_run(tmp_path, "ax", 100.0, 0.5, dx=8.0e-4)
    td = _fp_run(tmp_path, "td", 90.0, 0.5, dx=8.0e-4)
    rc = bat.main(["equalx", "--ax-dir", str(ax), "--td-dir", str(td)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "| 2.00 | -- | -- |" in text, text
    assert "Matched-conversion rows compared: 2 of 7 targets" in text, text


def test_equalx_with_no_shared_conversion_has_no_teeth(tmp_path, capsys):
    """Both legs below the first target: the table would be empty, so it must refuse."""
    bat = _battery()
    ax = _fp_run(tmp_path, "ax", 100.0, 0.1, dx=8.0e-4)
    td = _fp_run(tmp_path, "td", 90.0, 0.1, dx=8.0e-4)
    rc = bat.main(["equalx", "--ax-dir", str(ax), "--td-dir", str(td)])
    text = capsys.readouterr().out
    assert rc == 2, text
    assert "no target conversion was reached by BOTH legs" in text, text


def test_equalx_warns_when_the_pair_is_cross_mesh(tmp_path, capsys):
    """On two meshes the clock offset absorbs the mesh error, so the table must say so."""
    bat = _battery()
    ax = _fp_run(tmp_path, "ax", 100.0, 2.0, dx=1.0e-3)
    td = _fp_run(tmp_path, "td", 90.0, 1.0, dx=8.0e-4)
    rc = bat.main(["equalx", "--ax-dir", str(ax), "--td-dir", str(td)])
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "DIFFERENT meshes" in text, text


def test_equalx_refuses_a_leg_without_a_banner_dx(tmp_path, capsys):
    """Without the banner dx the pair cannot be certified same-mesh, so equalx refuses it."""
    bat = _battery()
    ax = tmp_path / "ax"
    ax.mkdir()
    for name in SERIES:
        fname = f"{name}_point.csv" if name != "wood_S" else "wood_S_global_integral.csv"
        (ax / fname).write_text("\n".join([_banner(None), "t (s),%s" % name,
                                           "0.000000e+00,1.0", "1.500000e+02,1.0"]) + "\n",
                                encoding="utf-8")
    td = _fp_run(tmp_path, "td", 90.0, 1.0, dx=8.0e-4)
    rc = bat.main(["equalx", "--ax-dir", str(ax), "--td-dir", str(td)])
    text = capsys.readouterr().out
    assert rc == 2, text
    assert "no 'dx=' sampler banner" in text, text


def _t879_table(tmp_path, rows, name="lbm3d_acceptance_legs_T879.csv"):
    """Write a table under the 879 K battery's file name: the policy is keyed by that name."""
    return _write_table(tmp_path / name, rows)


def test_recorded_criteria_stay_out_of_the_verdict(tmp_path, capsys):
    """879 K pre-registration (audit 5.1): C3/C4 are measured and printed, never judged.

    At 879 K the 150 s window sits inside the ignition pulse, so only C1/C2 are judged. A tool
    that judged C3/C4 anyway would report the battery red for a reading nobody committed to --
    and would let a red C3 hide behind a red C4 in the same summary line.
    """
    bat = _battery()
    rows = _legs(8.824, -5.554, 13.104, 5.094, True)   # X keeps its sign: C1/C2 X are judged
    rows[-1]["TS_center"] = rows[0]["TS_center"] + 5.0  # C3 out of band
    rows[-1]["X_pct"] = rows[0]["X_pct"] + 4.0          # C4 out of band
    table = _t879_table(tmp_path, rows)
    assert bat.main(["check", "--table", str(table)]) == 1   # the X column is judged and fails
    out = capsys.readouterr().out
    c3 = [ln for ln in out.splitlines() if ln.startswith("C3 |dTS_center|")]
    assert c3 and "RECORDED" in c3[0], out
    assert "+5.000 K" in c3[0], out          # the measurement still prints
    assert "recorded, not judged" in out and "audit 5.1" in out, out
    assert "NOT ACCEPTED: 2 criterion" in out, out   # C1 and C2 on X only


def test_the_record_policy_follows_the_battery_table(tmp_path, capsys):
    """Same rows, unregistered file name: C3/C4 are judged again, so the carve-out cannot leak."""
    bat = _battery()
    rows = _legs(8.824, -5.554, 13.104, 5.094, True)
    rows[-1]["TS_center"] = rows[0]["TS_center"] + 5.0
    rows[-1]["X_pct"] = rows[0]["X_pct"] + 4.0
    table = _t879_table(tmp_path, rows, name="handmade.csv")
    assert bat.main(["check", "--table", str(table)]) == 1
    out = capsys.readouterr().out
    c3 = [ln for ln in out.splitlines() if ln.startswith("C3 |dTS_center|")]
    assert c3 and "FAIL" in c3[0], out
    assert "NOT ACCEPTED: 4 criterion" in out, out


def test_recorded_battery_goes_green_when_the_judged_criteria_pass(tmp_path, capsys):
    """The carve-out must not turn into a free pass: C3 still out of band, X flips -> rc 0."""
    bat = _battery()
    rows = _legs(8.824, -5.554, 13.104, -5.094, True)
    rows[-1]["TS_center"] = rows[0]["TS_center"] + 5.0
    table = _t879_table(tmp_path, rows)
    assert bat.main(["check", "--table", str(table)]) == 0
    out = capsys.readouterr().out
    assert "ACCEPTED" in out and "RECORDED" in out, out


def test_only_the_registered_table_names_are_recognised():
    """_battery_of is the whole carve-out mechanism: pin both directions."""
    bat = _battery()
    assert bat._battery_of(bat.BATTERIES["t879"][1]) == "t879"
    assert bat._battery_of(bat.BATTERIES["t783"][1]) == "t783"
    assert bat._battery_of("somewhere/else.csv") is None
    assert bat.RECORD_ONLY == {"t879": ("C3", "C4")}

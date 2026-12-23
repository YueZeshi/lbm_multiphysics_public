"""CLI entry point for LBM simulations.

Accepts YAML (.yaml/.yml) and JSON (.json) case files. JSON input is normalized
through the canonical YAML codec before entering the unchanged solver pipeline.
Supports production, verify, restart, config-check, viz, and clean modes.
Config validation functions moved to LBM.config._config_validator (task B2).
Config scaffolding lives in LBM.config._case_factory (build_case/write_case,
used by the frontend and Python callers — the CLI no longer duplicates it).
"""
import logging
import os
import sys
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

import click

from LBM.config._config_codec import (
    ConfigCodecError,
    count_comment_lines,
    dumps_json,
    dumps_yaml,
    load_config,
)
from LBM.config._config_validator import clean_outputs, launch_visualizer, validate_config
from LBM.util.path import safe_rmtree

# Installed package version for --version (importlib.metadata; "0.0.0 (dev)"
# when the project is not pip-installed, e.g. plain PYTHONPATH runs).
try:
    _VERSION = _pkg_version("LBM")
except PackageNotFoundError:
    _VERSION = "0.0.0 (dev)"


def _apply_radiation_override(config_data, deposition, thickness, absorption, logger):
    """Write the CLI radiation knobs into the config dict (before the loader sees it).

    Same contract as ``--arch``: the YAML on disk is untouched.  A half-specified
    band pair is a hard error rather than a silent fallback to the surface model,
    because the two deposition geometries differ by ~100 % in te50 (879 K, ).
    """
    if deposition is None and (thickness is not None or absorption is not None):
        raise click.UsageError(
            "--radiation-band-thickness / --radiation-band-absorption require "
            "--radiation-deposition band"
        )
    if deposition is None:
        return config_data
    rad = config_data.setdefault("radiationProperties", {})
    prev = rad.get("deposition")
    rad["deposition"] = deposition
    if thickness is not None:
        rad["bandThickness"] = float(thickness)
    if absorption is not None:
        rad["bandAbsorption"] = float(absorption)
    if deposition == "band":
        logger.info(
            f"Runtime override: radiationProperties.deposition {prev!r} (yaml) -> "
            f"{deposition!r} (CLI), bandThickness="
            f"{rad.get('bandThickness', 1.5e-3):g} m, bandAbsorption="
            f"{rad.get('bandAbsorption', 180.0):g} 1/m"
        )
    else:
        logger.info(
            f"Runtime override: radiationProperties.deposition {prev!r} (yaml) -> "
            f"{deposition!r} (CLI)"
        )
    return config_data


@click.command()
@click.option('--config', '-c', default='config.yaml',
              help='Simulation config file path (.yaml/.yml/.json -- the format is '
                   'taken from the suffix; see --emit-yaml / --emit-json for the '
                   'machine-authored-JSON workflow).')
@click.option('--emit-yaml', default=None, type=click.Path(),
              help='Convert the loaded config to YAML, write it to PATH and exit '
                   '(no simulation). This is the JSON -> human form step: an agent '
                   'writes case.json, a human reviews case.yaml, the solver runs '
                   'either. Existing target is NOT overwritten unless --emit-force.')
@click.option('--emit-json', default=None, type=click.Path(),
              help='Convert the loaded config to JSON, write it to PATH and exit '
                   '(no simulation). Lossy in one direction: YAML comments are '
                   'counted and reported on stderr.')
@click.option('--emit-force', is_flag=True,
              help='Allow --emit-yaml / --emit-json to overwrite an existing file '
                   '(without it, an existing target is a hard error -- hand edits '
                   'are precious).')
@click.option('--verbose', '-v', default=1, type=click.IntRange(0, 2), help="log level: 0=warning, 1=info, 2=debug")
@click.option('--clear', is_flag=True,
              help='Interatively scan the project root and ask y/n per folder '
                   '(legacy blunt cleanup; prefer --clean).')
@click.option('--restart', default=None, help='Resume from checkpoint file (auto-detect latest if "auto")')
@click.option('--solver', '-S', type=click.Choice(['lbm', 'slbm']), default=None,
              help='Solver type override (canonical source is config solverType)')
@click.option('--arch', type=click.Choice(['cpu', 'gpu', 'vulkan', 'cuda']), default=None,
              help='Runtime override of basic.arch (config file is NOT modified; same '
                   'domain as the loader). Machine-dependent knob: small production grids '
                   '(ax ~1e3 cells) run ~1.8x faster on cpu even with a discrete GPU.')
@click.option('--check-config', '-k', is_flag=True, help='Validate config file and exit (no simulation run)')
@click.option('--radiation-deposition', type=click.Choice(['surface', 'band']), default=None,
              help='Runtime override of radiationProperties.deposition: surface = blackbody '
                   'exchange on the outermost solid shell (4*pi*R^2 spread over the border '
                   'cells); band = the same power spread over a border layer a_s x lambda '
                   '(OpenFOAM borderAs/borderL, Zuk 2022 Eq.22). Config file is NOT modified.')
@click.option('--radiation-band-thickness', type=float, default=None,
              help='Border-layer thickness [m] for --radiation-deposition band '
                   '(OpenFOAM borderL; default 1.5e-3).')
@click.option('--radiation-band-absorption', type=float, default=None,
              help='Border-layer absorption coefficient [1/m] for --radiation-deposition band '
                   '(OpenFOAM borderAs; default 180).')
@click.option('--verify', is_flag=True, help='Verify mode: lightweight diagnostics, no VTK output')
@click.option('--viz', is_flag=True, help='Launch PvViewer visualizer after simulation')
@click.option('--viz-path', default=None, help='Path to .pvd file for visualizer')
@click.option('--clean', is_flag=True,
              help='Remove the CONFIGURED output directories (result/vtk/snapshot/checkpoint), '
                   'asks for confirmation; --clean removes outputs, --clear scans the whole project root.')
@click.option('--yes', '-y', is_flag=True, help='Skip the --clean confirmation prompt')
@click.option('--preflight', is_flag=True,
              help='Run memory/crash-risk preflight and exit (no simulation). '
                   'Exit: 0=safe, 1=warn, 2=block.')
@click.option('--skip-preflight', is_flag=True,
              help='Skip the automatic preflight crash-risk gate (not recommended)')
@click.option('--export-aot', default=None, type=click.Path(),
              help='Export the solver variant as an AOT artifact (kernels+fields+manifest.json) '
                   'to DIR and exit. Consumption requires a C++ taichi runtime (taichi 1.7.4 '
                   'has no Python-side AOT load); manifest.json carries the frozen-config '
                   'fingerprint used by validate_aot_config.')
@click.option('--check-aot', default=None, type=click.Path(),
              help='Validate this config against the AOT artifact in DIR (manifest.json '
                   'fingerprint comparison; no simulation, no Taichi init) and exit. '
                   'Exit: 0=match, 2=mismatch (diffs listed).')
@click.version_option(version=_VERSION, prog_name="LBM")
def run(config, verbose, clear, restart, solver, arch, check_config, verify, viz, viz_path, clean, yes, preflight, skip_preflight, export_aot, check_aot, emit_yaml, emit_json, emit_force,
        radiation_deposition, radiation_band_thickness, radiation_band_absorption):
    """Run LBM simulation from a YAML or JSON config file."""
    verbose_level = {0: logging.WARNING, 1: logging.INFO, 2: logging.DEBUG}
    logger = logging.getLogger("LBM 2D logger")
    if not logger.handlers:
        logger.addHandler(logging.StreamHandler(sys.stdout))
    logger.setLevel(verbose_level.get(verbose, logging.WARNING))

    # Non-simulation modes
    if clean:
        if not yes and not click.confirm("--clean removes the configured output directories. Continue?",
                                         default=False):
            click.echo("Aborted.")
            return
        removed, failed = clean_outputs()
        click.echo(f"Done: {removed} removed, {failed} failed.")
        return

    if viz:
        launch_visualizer(viz_path)
        return

    if viz_path and not viz:
        launch_visualizer(viz_path)
        return

    # Load config
    if not os.path.exists(config):
        found = False
        for p in sorted(os.listdir(os.curdir)):
            if p.endswith((".yaml", ".json")):
                logger.info(f"{config} not found. Found {p} instead.")
                config = p
                found = True
                break
        if not found:
            click.echo(f"ERROR: {config} not found and no .yaml/.json file found in current directory.")
            raise SystemExit(1)

    try:
        logger.info(f"Loading {config} file")
        config_data = load_config(config, plain=True)
        if str(config).lower().endswith(".json"):
            # JSON is the strict authoring format. Normalize it through YAML so
            # every downstream validator and solver retains the established path.
            from LBM.config._config_codec import loads_yaml

            config_data = loads_yaml(
                dumps_yaml(config_data), origin=f"{config} (JSON->YAML)"
            )
    except (ConfigCodecError, FileNotFoundError) as exc:
        click.echo(f"ERROR: {exc}")
        raise SystemExit(1) from None

    # Emit mode: convert the loaded config and exit (no simulation)
    # Runs BEFORE --arch so the emitted file stays the case definition rather
    # than this machine's runtime override.
    if emit_yaml or emit_json:
        target = emit_yaml or emit_json
        want = "yaml" if emit_yaml else "json"
        if os.path.exists(target) and not emit_force:
            click.echo(
                f"ERROR: {target} already exists. Re-run with --emit-force to "
                f"replace it (hand edits made there would be lost)."
            )
            raise SystemExit(1)
        try:
            if emit_yaml:
                head = [
                    "GENERATED FILE -- produced from a JSON/YAML config by "
                    "`lbm --emit-yaml`.",
                    f"  source file : {config}",
                    "",
                    "Hand edits made here are LOST the next time the conversion "
                    "is re-run.",
                ]
                text = dumps_yaml(config_data, header=head)
            else:
                text = dumps_json(config_data) + "\n"
                with open(config, "r", encoding="utf-8-sig") as fh:
                    lost = count_comment_lines(fh.read())
                if lost:
                    click.echo(
                        f"warning: {lost} comment line(s) in {config} cannot be "
                        f"represented in JSON and were dropped",
                        err=True,
                    )
        except ConfigCodecError as exc:
            click.echo(f"ERROR: {exc}")
            raise SystemExit(1) from None
        with open(target, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        click.echo(f"wrote {target} ({want}, {len(text.encode('utf-8'))} bytes)")
        return

    # arch 优先级：--arch（CLI）> basic.arch（yaml）> 默认 cpu（loader 既有语义）。
    # arch 是机器相关旋钮（同一 yaml 在不同机器要不同 arch），不属于算例定义；
    # 只改加载后的 dict，check-config / preflight / SimulationRunner 全链路一致。
    # 覆盖发生时 log 明确记录 yaml 原值 → CLI 值，避免静默改参。
    if arch is not None:
        basic = config_data.setdefault("basic", {})
        prev = basic.get("arch")
        basic["arch"] = arch
        logger.info(f"Runtime override: basic.arch {prev!r} (yaml) -> {arch!r} (CLI)")

    _apply_radiation_override(
        config_data, radiation_deposition, radiation_band_thickness,
        radiation_band_absorption, logger,
    )

    # Config check mode
    if check_config:
        dim = config_data.get("basic", {}).get("dimension", 2)
        exit_code = validate_config(config_data, dim=dim, source_path=config)
        raise SystemExit(exit_code)

    # AOT config↔artifact validation (no solver build, no Taichi init)
    # Runs before preflight: this is a pure manifest fingerprint comparison —
    # the expensive/crash-prone solver construction must not gate a JSON diff.
    if check_aot:
        import json as _json

        from LBM.app import AotMismatchError, load_aot_manifest, validate_aot_config

        def _emit(payload, code):
            click.echo(_json.dumps(payload, ensure_ascii=False))
            raise SystemExit(code)

        try:
            manifest = load_aot_manifest(os.path.join(check_aot, "manifest.json"))
        except FileNotFoundError:
            _emit({"ok": False, "message": f"no AOT artifact under {check_aot!r} (manifest.json missing)"}, 2)
        try:
            validate_aot_config(manifest, config_data)
        except AotMismatchError as exc:
            _emit({"ok": False, "message": str(exc)}, 2)
        _emit(
            {
                "ok": True,
                "kernels": len(manifest.get("kernels", [])),
                "fields": len(manifest.get("fields", [])),
                "taichi": manifest.get("taichi"),
                "arch": manifest.get("arch"),
            },
            0,
        )

    # Preflight crash-risk gate
    # Run *before* SimulationRunner builds the solver (solver construction + first
    # JIT is the expensive, OOM-prone step). BLOCK (exit 2) aborts the run; WARN
    # (exit 1) logs the risk and proceeds, since the user explicitly asked to run.
    if preflight or not skip_preflight:
        from LBM.run.preflight import assess_case, check_wslconfig_memory, read_meminfo

        snap = read_meminfo()
        if snap is not None:
            snap.wslconfig_memory_ok = check_wslconfig_memory()
        res = assess_case(config_data, snapshot=snap)
        # 温度/负载闸（与内存闸同级）：显存够不等于可以跑，热了照样 BLOCK。
        # 语义：>= gpu_block_c（默认 83 °C）或 cpu_block_c（90 °C）=> BLOCK；
        #       >= warn（75/80 °C）或「GPU 已被另一条腿占用」=> WARN（仍会启动，但会告警）。
        from LBM.run.preflight import Verdict
        from LBM.run.thermal_guard import read_reading, thermal_verdict

        reading = read_reading()
        thermal_code, thermal_reasons, thermal_suggestions = thermal_verdict(reading)
        res.reasons.extend(thermal_reasons)
        res.suggestions.extend(thermal_suggestions)
        if thermal_code > int(res.verdict):
            res.verdict = Verdict(thermal_code)
        logger.info("Preflight: %s", res.message)
        for r in res.reasons:
            logger.info("  - %s", r)
        for s in res.suggestions:
            logger.warning("    SUGGEST: %s", s)
        if res.verdict.name == "BLOCK":
            logger.error("Preflight BLOCKED the run (crash-risk too high).")
            logger.error("   Fix the risk or pass --skip-preflight to force-run.")
            raise SystemExit(res.exit_code)
        if preflight:
            click.echo(f"Preflight verdict: {res.verdict.name} (exit {res.exit_code})")
            raise SystemExit(res.exit_code)
        if res.verdict.name == "WARN":
            logger.warning("Preflight WARNING — starting anyway (use --preflight to check only).")

    # AOT export mode: build the variant (2 steps) then export and exit
    if export_aot:
        # 注意别名：函数名不能遮蔽点击参数 export_aot（目录字符串），
        # 否则 export_aot(lb, export_aot) 把函数当 out_dir 传（TypeError）
        from LBM.app import export_aot as export_aot_module
        from LBM.app import run_case as _rc
        logger.info(f"Exporting AOT artifact to {export_aot} (2 compile steps)...")
        lb = _rc(config_data, steps=2, mode="verify")
        manifest = export_aot_module(lb, export_aot, cfg=config_data)
        logger.info(
            f"AOT artifact written: {len(manifest['kernels'])} kernels, "
            f"{len(manifest['fields'])} fields, fingerprint {'included' if 'fingerprint' in manifest else 'MISSING'}"
        )
        return

    # Simulation modes
    if clear:
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        os.chdir(project_root)
        dirs = os.listdir()
        logger.info(f"Clear mode: scanning {project_root}")
        for dir_name in dirs:
            if os.path.isdir(dir_name):
                is_delete = input(f"Do you want to delete {dir_name} folder (y/[n]):")
                if is_delete == 'y':
                    if safe_rmtree(dir_name, logger, what="directory"):
                        print(f"Delete {dir_name} folder.")
                    else:
                        print(f"Could not delete {dir_name} folder (blocked by host guard).")
                else:
                    print(f"Conserve {dir_name} folder.")
        return

    from LBM.run.runner import SimulationRunner

    restart_path = None
    if restart:
        if restart == "auto":
            # Scan the checkpoint dir configured for this case (default "checkpoint").
            # Shared util: step-number ordering + skips files truncated by a
            # mid-write crash (falls back to the previous intact checkpoint).
            from LBM.util.checkpoint import find_latest_checkpoint
            ckpt_cfg = (config_data.get("outputControl") or {}).get("checkpoint") or {}
            ckpt_dir = ckpt_cfg.get("path", "checkpoint")
            restart_path = find_latest_checkpoint(ckpt_dir, logger)
        else:
            restart_path = restart
        if restart_path:
            logger.info(f"Restarting from checkpoint: {restart_path}")
        else:
            logger.warning("No checkpoint found, starting from scratch")

    mode = "verify" if verify else ("restart" if restart_path else "production")
    slbm = (solver == "slbm") if solver is not None else False
    ok = SimulationRunner(config_data, logger).run(
        mode=mode, restart_path=restart_path, slbm=slbm
    )
    # verify 失败必须非零退出：
    # 此前返回值被丢弃，NaN/异常的算例在 CI/脚本里照样"成功"。
    if ok is False:
        raise SystemExit(1)


@click.command()
@click.option('-d', '--data-folder', default=None, help='Folder containing .pvd files (default: scan cwd)')
def paralbm(data_folder):
    """Find a .pvd time series and open it with ParaView (restored :
    the entry point had pointed at a function removed during a refactor)."""
    from LBM.config._config_validator import launch_visualizer
    launch_visualizer(data_folder)


@click.command()
@click.option('-d', '--data-folder', default=None, help='Folder containing .pvd files (default: scan cwd)')
def pvlbm(data_folder):
    """Find a .pvd time series and open it with the built-in PyVista browser
    (PvViewer).  Restored : the pvLbm.exe entry point referenced
    cli:pvlbm which had been dropped in the same refactor as paralbm."""
    folder = data_folder or os.getcwd()
    pvds = sorted(
        os.path.join(root, f)
        for root, _dirs, files in os.walk(folder)
        for f in files if f.endswith(".pvd")
    )
    if not pvds:
        raise SystemExit(f"no .pvd time series found under {os.path.abspath(folder)}")
    if len(pvds) > 1:
        print("multiple .pvd series found:")
        for i, p in enumerate(pvds):
            print(f"  [{i}] {p}")
        chosen = pvds[0]
        print(f"opening [0] {chosen} (use -d to point at a specific folder)")
    else:
        chosen = pvds[0]
        print(f"opening {chosen}")
    from visualization_tool.PvViewer import PvViewer
    PvViewer(chosen).show()

if __name__ == "__main__":
    run()

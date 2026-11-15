"""Optional out-of-process Nsight launcher; never profiles normal training implicitly.

python -m hytorch.nsight doctor
python -m hytorch.nsight run --tool nsys --gpu GPU-... -- python train.py
"""
import argparse
import csv
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time


REPORTS = ('cuda_gpu_kern_sum', 'cuda_api_sum', 'nvtx_sum', 'nvtx_kern_sum')


def find_tool(tool, explicit=None):
    """Explicit path, environment override, then PATH and common installations."""
    if tool not in ('nsys', 'ncu'):
        raise ValueError('tool must be nsys or ncu')
    override = explicit or os.environ.get('HYTORCH_' + tool.upper())
    if override:
        path = shutil.which(str(override))
        return str(Path(path).resolve()) if path else None
    path = shutil.which(tool)
    if path:
        return str(Path(path).resolve())
    patterns = (('/opt/nvidia/nsight-systems/*/bin/nsys', '/usr/local/cuda*/bin/nsys')
                if tool == 'nsys' else
                ('/opt/nvidia/nsight-compute/*/ncu', '/usr/local/cuda*/bin/ncu'))
    import glob
    for pattern in patterns:
        paths = sorted(glob.glob(pattern), key=lambda p: tuple(int(n) for n in re.findall(r'\d+', p)), reverse=True)
        for path in paths:
            if os.path.isfile(path) and os.access(path, os.X_OK):
                return str(Path(path).resolve())
    return None


def _write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')


def _capture(argv, timeout=15):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        return dict(argv=argv, exit_code=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(argv=argv, exit_code=None, error=str(exc))


def doctor(nsys=None, ncu=None):
    """Read-only inventory. Installation is not proof of counter access."""
    result = {'tools': {}, 'counter_access': 'requires_actual_profile',
              'gpu_policy': 'Check permission and occupancy before selecting a GPU; no automatic selection.'}
    for name, override in [('nsys', nsys), ('ncu', ncu)]:
        path = find_tool(name, override)
        result['tools'][name] = {'path': path, 'version': _capture([path, '--version']) if path else None}
    for key, cmd in [('gpus', ['nvidia-smi', '--query-gpu=index,uuid,name,utilization.gpu,memory.used', '--format=csv']),
                     ('processes', ['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,process_name,used_memory', '--format=csv'])]:
        result[key] = _capture(cmd)
    try:
        result['profiling_driver_params'] = [line for line in Path('/proc/driver/nvidia/params').read_text().splitlines()
                                             if 'profiling' in line.lower()]
    except OSError as exc:
        result['profiling_driver_params'] = str(exc)
    result['uid'] = os.getuid() if hasattr(os, 'getuid') else None
    return result


def csv_records(text, required):
    """Skip tool banners, retain quoted multi-line CSV fields, never invent rows."""
    lines = text.splitlines(keepends=True)
    for i, line in enumerate(lines):
        fields = next(csv.reader([line]), [])
        if set(required).issubset(fields):
            result = []
            for row in csv.DictReader(io.StringIO(''.join(lines[i:]))):
                if None not in row and all(row.get(k) not in (None, '') for k in required):
                    result.append(row)
            return result
    return []


def valid_metric(row):
    try:
        return bool(row.get('Metric Name')) and math.isfinite(float(row['Metric Value'].replace(',', '')))
    except (KeyError, ValueError, TypeError):
        return False


def diagnose(text, exit_code, rows):
    # Specific diagnostics take precedence over a generic nonzero exit status.
    if 'ERR_NVGPUCTRPERM' in text:
        return 'counter_permission_denied'
    if 'InterprocessLockFailed' in text or 'Failed to open/create lock file' in text:
        return 'interprocess_lock_failed'
    if 'ERR_NVGPUCTRBUSY' in text or 'Profiling failed because a driver resource was unavailable' in text:
        return 'counter_resource_busy'
    if exit_code is None:
        return 'launch_failed_or_timeout'
    if exit_code != 0:
        return 'tool_or_application_failed'
    return 'success' if rows else 'no_metrics_collected'


def build_command(tool, executable, command, output, *, phase=None, kernel=None,
                  launch_count=1, launch_skip=0, sections=(), ncu_help=''):
    if not command or isinstance(command, (str, bytes)):
        raise ValueError('command must be a nonempty argument list, not a shell string')
    if phase and not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*', phase):
        raise ValueError('phase must be an identifier')
    if launch_count <= 0 or launch_skip < 0:
        raise ValueError('launch_count must be positive; launch_skip must be nonnegative')
    if tool == 'nsys':
        if phase or kernel or sections:
            raise ValueError('phase/kernel/section filters are NCU options; use a short target for Systems')
        return [executable, 'profile', '--trace=cuda,nvtx,osrt', '--sample=none', '--cpuctxsw=none',
                '--output=' + str(output)] + list(command)
    if tool != 'ncu':
        raise ValueError('unknown tool')
    args = [executable, '--clock-control', 'none', '--cache-control', 'none',
            '--launch-count', str(launch_count), '--launch-skip', str(launch_skip), '--export', str(output)]
    if '--pipeline-boost-state' in ncu_help:
        args += ['--pipeline-boost-state', 'dynamic']
    if sections:
        for section in sections:
            args += ['--section', section]
    else:
        args += ['--set', 'basic']
    if phase:
        args += ['--nvtx', '--nvtx-include', 'hytorch_' + phase + '/']
    if kernel:
        args += ['--kernel-name', kernel]
    return args + list(command)


def _execute(argv, directory, stem, env, cwd, timeout):
    """Stop our child on timeout; POSIX also terminates its process group."""
    started = time.monotonic()
    record = dict(argv=argv, exit_code=None, timeout=False)
    with (directory / (stem + '.stdout')).open('w') as stdout, (directory / (stem + '.stderr')).open('w') as stderr:
        try:
            p = subprocess.Popen(argv, stdout=stdout, stderr=stderr, env=env, cwd=cwd,
                                 start_new_session=True)
        except OSError as exc:
            record['error'] = str(exc)
        else:
            try:
                record['exit_code'] = p.wait(timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                record['timeout'] = isinstance(exc, subprocess.TimeoutExpired)
                record['interrupted'] = isinstance(exc, KeyboardInterrupt)
                # The process may exit concurrently with the timeout.
                try:
                    if os.name == 'nt':
                        p.terminate()
                    else:
                        os.killpg(p.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    p.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    try:
                        if os.name == 'nt':
                            p.kill()
                        else:
                            os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    p.wait()
                record['exit_code'] = p.returncode
    record['wall_s_including_profiler'] = time.monotonic() - started
    _write_json(directory / (stem + '.json'), record)
    return record


def run_profile(tool, command, *, output_dir='runs/nsight', executable=None, gpu=None,
                phase=None, kernel=None, launch_count=1, launch_skip=0, sections=(),
                timeout=120, cwd=None):
    """Run an explicitly selected short workload; no attaching, retraining or retries.

    gpu sets CUDA_VISIBLE_DEVICES only in the child. Caller must verify exclusive
    availability/authorization. No clock changes, driver edits or lock workarounds.
    The child must instantiate an enabled TrainingMonitor for monitor/NVTX output.
    """
    if tool not in ('nsys', 'ncu'):
        raise ValueError('tool must be nsys or ncu')
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('timeout must be finite and positive')
    # Validate even when the selected tool is missing.
    build_command(tool, 'tool', command, 'trace', phase=phase, kernel=kernel,
                  launch_count=launch_count, launch_skip=launch_skip, sections=sections)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=tool + '_', dir=root))
    executable = find_tool(tool, executable)
    manifest = dict(schema_version=1, run_id=directory.name, tool=tool, executable=executable,
                    cwd=str(Path(cwd or os.getcwd()).resolve()), target_argv=list(command),
                    diagnostic_only=True, formal_training_benchmark=False,
                    notes=['Profiler replay/tracing perturbs execution; do not compare this wall time with formal training.',
                           'Monitor and profiler use run ID/NVTX labels; no cross-run timestamp join.',
                           'Systems capture includes initialization; use NVTX to inspect training phases.',
                           'GPU metrics sampling is not enabled by this Systems preset.'],
                    requested_gpu=gpu, status='not_started', metric_rows=0)
    if executable is None:
        manifest['status'] = 'not_installed_or_invalid_path'
    elif gpu is None and not os.environ.get('CUDA_VISIBLE_DEVICES'):
        manifest['status'] = 'gpu_selection_required'
    else:
        env = os.environ.copy()
        env.update(HYTORCH_MONITOR_NVTX='1', HYTORCH_MONITOR_OUTPUT=str(directory / 'monitor'),
                   HYTORCH_PROFILER_TOOL=tool, HYTORCH_PROFILER_RUN_ID=directory.name)
        if gpu is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        manifest['cuda_visible_devices'] = env.get('CUDA_VISIBLE_DEVICES')
        manifest['version'] = _capture([executable, '--version'])
        help_text = _capture([executable, '--help']).get('stdout', '') if tool == 'ncu' else ''
        if tool == 'ncu':
            # Save actual supported sets/sections before collecting. Invalid sections
            # are reported by the tool without silently substituting another preset.
            for flag in ('--list-sets', '--list-sections'):
                _write_json(directory / (flag[2:] + '.json'), _capture([executable, flag]))
        argv = build_command(tool, executable, command, directory / 'trace', phase=phase, kernel=kernel,
                             launch_count=launch_count, launch_skip=launch_skip, sections=sections, ncu_help=help_text)
        record = _execute(argv, directory, 'capture', env, manifest['cwd'], timeout)
        manifest['capture'] = record
        raw = (directory / 'capture.stdout').read_text(errors='replace') + (directory / 'capture.stderr').read_text(errors='replace')
        report = directory / ('trace.nsys-rep' if tool == 'nsys' else 'trace.ncu-rep')
        manifest['report'] = report.name if report.exists() else None
        rows, exports = [], {}
        if record['exit_code'] == 0 and not record['timeout'] and report.exists():
            jobs = [(name, [executable, 'stats', '--report', name, '--format', 'csv', str(report)]) for name in REPORTS] if tool == 'nsys' else [
                ('metrics', [executable, '--import', str(report), '--csv', '--page', 'raw'])]
            for name, args in jobs:
                # The first stats command exports this fresh report to SQLite.
                # Reuse that exact database, not the .nsys-rep mtime heuristic:
                # some installations timestamp the report slightly in the future.
                sqlite = directory / 'trace.sqlite'
                if tool == 'nsys' and name != REPORTS[0] and sqlite.exists():
                    args[-1] = str(sqlite)
                exported = _execute(args, directory, name, env, manifest['cwd'], timeout)
                content = (directory / (name + '.stdout')).read_text(errors='replace')
                required = ['Metric Name', 'Metric Value'] if tool == 'ncu' else ['Total Time (ns)']
                parsed = csv_records(content, required) if exported['exit_code'] == 0 else []
                if tool == 'ncu':
                    parsed = [row for row in parsed if valid_metric(row)]
                exports[name] = dict(exit_code=exported['exit_code'], rows=len(parsed))
                if parsed:
                    with (directory / (name + '.csv')).open('w', newline='') as f:
                        writer = csv.DictWriter(f, fieldnames=list(parsed[0]))
                        writer.writeheader()
                        writer.writerows(parsed)
                if name in ('metrics', 'cuda_gpu_kern_sum'):
                    rows = parsed
        manifest['exports'] = exports
        manifest['metric_rows'] = len(rows)
        manifest['status'] = ('timeout' if record['timeout'] else 'interrupted' if record.get('interrupted') else
                              diagnose(raw, record['exit_code'], rows))
        if manifest['status'] == 'success' and any(not e['rows'] for e in exports.values()):
            manifest['status'] = 'partial_success'
    summaries = []
    for path in sorted((directory / 'monitor').glob('run_*/SUMMARY.json')):
        try:
            summary = json.loads(path.read_text())
            if summary.get('profiler_run_id') == directory.name:
                summaries.append(dict(path=str(path.relative_to(directory)), summary=summary))
        except (OSError, ValueError):
            pass
    manifest['monitor_runs'] = summaries
    manifest['monitor_link_status'] = 'linked' if summaries else 'no_monitor_output'
    _write_json(directory / 'SESSION.json', manifest)
    advice = {'counter_permission_denied': 'Ask the administrator about GPU counter permissions; no automatic privilege changes.',
              'gpu_selection_required': 'Select an authorized idle GPU with --gpu, or explicitly set CUDA_VISIBLE_DEVICES. No target was launched.',
              'interprocess_lock_failed': 'Coordinate the shared NCU lock with its owner/administrator; no lock removal or TMPDIR workaround was applied.',
              'counter_resource_busy': 'Counters are busy; retry only after coordinating GPU/profiler use.',
              'no_metrics_collected': 'Inspect logs, filter matches and report export; program success is not profiling success.',
              'not_installed_or_invalid_path': 'Specify --executable or HYTORCH_NSYS/HYTORCH_NCU; no installation is attempted.'}
    (directory / 'REPORT.md').write_text(
        '# HyTorch Nsight 诊断\n\n'
        f'- 工具：{tool}\n- 状态：{manifest["status"]}\n- 实际导入指标/Kernel 汇总行数：{manifest["metric_rows"]}\n'
        f'- 监控关联：{manifest["monitor_link_status"]}\n\n'
        + advice.get(manifest['status'], '查看 SESSION.json、capture 日志及原始 profiler 报告。')
        + '\n\n本次为诊断采集，不能作为无 profiler 的端到端测速。CPU 区间、GPU Event 区间与 kernel 累计时间不能直接相加。'
        + '\n监控阶段采用 hytorch_forward / hytorch_backward 等 NVTX 标记；资源曲线仍由 TrainingMonitor 采样。\n', encoding='utf-8')
    return directory, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    d = sub.add_parser('doctor', help='read-only inventory; does not initialize CUDA')
    d.add_argument('--nsys'); d.add_argument('--ncu')
    r = sub.add_parser('run', help='run a short diagnostic on an already verified, authorized GPU')
    r.add_argument('--tool', choices=['nsys', 'ncu'], required=True)
    r.add_argument('--executable'); r.add_argument('--gpu', help='physical GPU UUID preferred; explicit child CUDA_VISIBLE_DEVICES')
    r.add_argument('--output', default='runs/nsight'); r.add_argument('--timeout', type=float, default=120)
    r.add_argument('--phase'); r.add_argument('--kernel')
    r.add_argument('--launch-count', type=int, default=1); r.add_argument('--launch-skip', type=int, default=0)
    r.add_argument('--section', action='append', default=[])
    r.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action == 'doctor':
        print(json.dumps(doctor(args.nsys, args.ncu), ensure_ascii=False, indent=2))
        return 0
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('target command is required after --')
    try:
        directory, result = run_profile(args.tool, command, output_dir=args.output, executable=args.executable,
            gpu=args.gpu, phase=args.phase, kernel=args.kernel, launch_count=args.launch_count,
            launch_skip=args.launch_skip, sections=args.section, timeout=args.timeout)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(dict(directory=str(directory), status=result['status'], metric_rows=result['metric_rows']), ensure_ascii=False))
    return 0 if result['status'] in ('success', 'partial_success') else 2


if __name__ == '__main__':
    raise SystemExit(main())

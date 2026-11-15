"""Nsight integration contracts: no profiler/GPU dependency for these tests."""
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import hytorch.nsight as ns
import hytorch.training_monitor as tm


def test_command_safety_and_filters(tmp_path):
    target = ['python', 'file with spaces.py', '$(touch should_not_exist)']
    cmd = ns.build_command('ncu', '/path with spaces/ncu', target, tmp_path / 'trace',
                           phase='backward', launch_count=3, sections=['Occupancy'],
                           ncu_help='--pipeline-boost-state')
    assert cmd[-3:] == target
    assert 'hytorch_backward/' in cmd and 'Occupancy' in cmd
    assert cmd[cmd.index('--clock-control') + 1] == 'none'
    assert cmd[cmd.index('--pipeline-boost-state') + 1] == 'dynamic'
    assert '--set' not in cmd
    for options in [dict(phase='bad range'), dict(launch_count=0), dict(launch_skip=-1)]:
        with pytest.raises(ValueError):
            ns.build_command('ncu', 'ncu', target, 'trace', **options)
    with pytest.raises(ValueError): ns.build_command('ncu', 'ncu', 'python script.py', 'trace')
    with pytest.raises(ValueError): ns.build_command('nsys', 'nsys', target, 'trace', phase='forward')


def test_csv_banner_quotes_and_invalid_metrics():
    text = '==PROF== message\n"ID","Metric Name","Metric Value","Kernel Name"\n"0","cycles","1,234","kernel<int, float>"\n"1","cycles","n/a","x"\n'
    rows = ns.csv_records(text, ['Metric Name', 'Metric Value'])
    assert len(rows) == 2 and rows[0]['Kernel Name'] == 'kernel<int, float>'
    assert [ns.valid_metric(row) for row in rows] == [True, False]
    assert ns.csv_records('program succeeded\n', ['Metric Name']) == []


@pytest.mark.parametrize('log,code,rows,status', [
    ('ERR_NVGPUCTRPERM', 0, [{}], 'counter_permission_denied'),
    ('InterprocessLockFailed', 9, [], 'interprocess_lock_failed'),
    ('ERR_NVGPUCTRBUSY', 1, [], 'counter_resource_busy'),
    ('', 1, [], 'tool_or_application_failed'),
    ('', None, [], 'launch_failed_or_timeout'),
    ('program succeeded', 0, [], 'no_metrics_collected'),
    ('', 0, [{}], 'success'),
])
def test_failure_classification(log, code, rows, status):
    assert ns.diagnose(log, code, rows) == status


def test_missing_tool_and_no_overwrite(tmp_path):
    dirs = []
    for _ in range(2):
        directory, result = ns.run_profile('ncu', ['python', 'target.py'], output_dir=tmp_path,
                                            executable='/does/not/exist')
        dirs.append(directory)
        assert result['status'] == 'not_installed_or_invalid_path'
        assert result['metric_rows'] == 0 and (directory / 'REPORT.md').exists()
    assert dirs[0] != dirs[1]


def test_nvtx_balanced_exception_and_reuse(tmp_path, monkeypatch):
    calls = []
    api = SimpleNamespace(push_range=lambda name: calls.append(('push', name)), pop_range=lambda: calls.append(('pop',)))
    monkeypatch.setattr(tm.importlib, 'import_module', lambda _: api)
    m = tm.TrainingMonitor(enabled=True, resources=False, cuda_backend=None, gpu_index=None,
                           nvtx=True, output_dir=tmp_path)
    with pytest.raises(ValueError, match='training error'):
        with m:
            with m.step(4):
                with m.phase('backward'):
                    raise ValueError('training error')
    assert calls == [('push', 'hytorch_step_4'), ('push', 'hytorch_backward'), ('pop',), ('pop',)]
    assert m.summary()['nvtx_status'] == 'ENABLED'
    with m:
        with m.step(0): pass
    assert calls[-2:] == [('push', 'hytorch_step_0'), ('pop',)]


def test_nvtx_failure_does_not_mask_training_error(tmp_path, monkeypatch):
    def fail(*args): raise RuntimeError('nvtx broken')
    monkeypatch.setattr(tm.importlib, 'import_module', lambda _: SimpleNamespace(push_range=fail))
    with pytest.raises(ValueError, match='original'):
        with tm.TrainingMonitor(enabled=True, resources=False, cuda_backend=None, nvtx=True, output_dir=tmp_path) as m:
            with m.step(0): raise ValueError('original')
    assert m.steps[0]['status'] == 'ERROR' and m.nvtx_status == 'UNAVAILABLE'


def test_disabled_nvtx_no_import(tmp_path, monkeypatch):
    monkeypatch.setattr(tm.importlib, 'import_module', lambda _: pytest.fail('unexpected import'))
    with tm.TrainingMonitor(nvtx=True, output_dir=tmp_path) as m:
        with m.step(0):
            with m.phase('forward'): pass
    assert list(tmp_path.iterdir()) == []


def test_child_link_environment(tmp_path, monkeypatch):
    monkeypatch.setenv('HYTORCH_PROFILER_TOOL', 'ncu')
    monkeypatch.setenv('HYTORCH_PROFILER_RUN_ID', 'test-run')
    monkeypatch.setenv('HYTORCH_MONITOR_OUTPUT', str(tmp_path / 'redirected'))
    with tm.TrainingMonitor(enabled=True, resources=False, cuda_backend=None, output_dir=tmp_path / 'original') as m:
        with m.step(0): pass
    assert m.run_dir.parent == tmp_path / 'redirected'
    summary = json.loads((m.run_dir / 'SUMMARY.json').read_text())
    assert summary['profiler_run_id'] == 'test-run'
    assert summary['performance_measurement_kind'] == 'profiler_diagnostic'


@pytest.fixture
def fake_tool(tmp_path, monkeypatch):
    path = tmp_path / 'fake profiler'
    path.write_text('#!' + sys.executable + '\n' + '''
import json, os, pathlib, sys
args = sys.argv[1:]
if '--version' in args or '--help' in args or '--list-sets' in args or '--list-sections' in args:
    print('fake --pipeline-boost-state'); sys.exit(0)
if 'stats' in args:
    if args[-1].endswith('.nsys-rep'):
        pathlib.Path(args[-1]).with_suffix('.sqlite').write_text('fixture sqlite')
    print('"Time (%)","Total Time (ns)","Name"\\n"100","1000","fake_kernel"'); sys.exit(0)
if '--import' in args:
    print('"ID","Metric Name","Metric Unit","Metric Value"\\n"0","fake_cycles","cycle","42"'); sys.exit(0)
if os.environ.get('FAKE_NO_REPORT'): sys.exit(0)
if '--export' in args:
    prefix = args[args.index('--export')+1]; suffix = '.ncu-rep'
else:
    prefix = next(a.split('=',1)[1] for a in args if a.startswith('--output=')); suffix = '.nsys-rep'
pathlib.Path(prefix + suffix).write_text('fake fixture report')
root = pathlib.Path(os.environ['HYTORCH_MONITOR_OUTPUT']) / 'run_test'
root.mkdir(parents=True)
(root / 'SUMMARY.json').write_text(json.dumps({'profiler_run_id':os.environ['HYTORCH_PROFILER_RUN_ID']}))
''')
    path.chmod(0o755)
    # Windows does not execute shebang scripts. Keep real subprocess coverage
    # by launching only this fixture through the current Python interpreter.
    if os.name == 'nt':
        original_popen = ns.subprocess.Popen
        def launch_fixture(argv, *args, **kwargs):
            if str(argv[0]) == str(path):
                argv = [sys.executable, *argv]
            return original_popen(argv, *args, **kwargs)
        monkeypatch.setattr(ns.subprocess, 'Popen', launch_fixture)
    return path


@pytest.mark.parametrize('tool', ['nsys', 'ncu'])
def test_real_subprocess_export_and_link(tmp_path, fake_tool, tool):
    old = os.environ.get('CUDA_VISIBLE_DEVICES')
    directory, result = ns.run_profile(tool, ['unused target'], executable=fake_tool,
                                        output_dir=tmp_path / 'out', gpu='GPU-test')
    assert result['status'] == 'success' and result['metric_rows'] == 1
    assert result['monitor_link_status'] == 'linked'
    assert result['cuda_visible_devices'] == 'GPU-test'
    if tool == 'nsys':
        exported = json.loads((directory / 'nvtx_kern_sum.json').read_text())
        assert exported['argv'][-1].endswith('.sqlite')
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == old
    assert (directory / ('metrics.csv' if tool == 'ncu' else 'cuda_gpu_kern_sum.csv')).exists()


def test_successful_program_without_report_not_profile_success(tmp_path, fake_tool, monkeypatch):
    monkeypatch.setenv('FAKE_NO_REPORT', '1')
    _, result = ns.run_profile('ncu', ['target'], executable=fake_tool, output_dir=tmp_path / 'out', gpu='GPU-test')
    assert result['status'] == 'no_metrics_collected'


def test_no_implicit_gpu_zero(tmp_path, fake_tool, monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    directory, result = ns.run_profile('nsys', ['target'], executable=fake_tool, output_dir=tmp_path / 'out')
    assert result['status'] == 'gpu_selection_required'
    assert not (directory / 'capture.json').exists()


def test_timeout_terminates_own_child(tmp_path):
    record = ns._execute([sys.executable, '-c', 'import time; time.sleep(30)'], tmp_path,
                         'timeout', os.environ.copy(), str(tmp_path), .05)
    assert record['timeout'] and record['exit_code'] != 0
    assert record['wall_s_including_profiler'] < 8

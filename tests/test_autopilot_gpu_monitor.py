import json
from types import SimpleNamespace
import pytest
from autopilot.gpu_monitor import GPUMonitor


class Fake:
    def __init__(self, **kw):
        self.gpu_samples, self.errors = [], []
        self.running = False
    def start(self):
        self.running = True
    def stop(self):
        self.running = False


def test_windows_multigpu_missing_and_idempotence(tmp_path):
    m = GPUMonitor('test',[0,1],tmp_path,factory=Fake).start()
    for t,u,mem in [(0.1,20,100),(0.3,80,200),(1.0,100,300)]:
        m.monitors[0].gpu_samples.append(dict(monotonic_ns=m.started+int(t*1e9),
            gpu_utilization_pct=u,gpu_used_bytes=mem,gpu_uuid='GPU-0'))
    r = m.read_window('one',0,1,'train',1)
    a,b = r['payload']['devices']
    assert a['utilization_pct']==50 and a['memory_used_bytes']==200
    assert a['quality']=='ok' and b['quality']=='unavailable'
    assert 'utilization_pct' not in b
    assert m.read_window('one',0,1,'train',1)==r
    r['payload']['devices'].clear()
    assert len(m.windows[0]['payload']['devices'])==2
    m.stop(); m.stop()
    assert not any(x.running for x in m.monitors.values())
    assert len(json.loads((tmp_path/'windows.json').read_text()))==1


def test_exception_keeps_incomplete_window(tmp_path):
    m=GPUMonitor('test',[0],tmp_path,factory=Fake).start()
    with pytest.raises(RuntimeError):
        with m.phase('train',2):
            raise RuntimeError('training failed')
    m.stop()
    w=m.windows[0]['payload']
    assert not w['window']['complete'] and w['epoch']==1


def test_invalid_devices(tmp_path):
    with pytest.raises(ValueError):
        GPUMonitor('test',[0,0],tmp_path,factory=Fake)


def test_sampler_failure_and_crossing_sample(tmp_path):
    class Broken(Fake):
        def start(self):
            raise RuntimeError('cannot start')
    m=GPUMonitor('test',[0],tmp_path,factory=Broken).start()
    m.monitors[0].gpu_samples.append(dict(monotonic_ns=m.started+900000000,
        sample_collection_s=.2,gpu_utilization_pct=40,gpu_used_bytes=20))
    r=m.read_window('one',0,1,'train',1)
    assert r['payload']['devices'][0]['sample_count']==0
    assert m.errors
    m.stop()


def test_window_failure_preserves_training_exception(tmp_path,monkeypatch):
    m=GPUMonitor('test',[0],tmp_path,factory=Fake).start()
    def broken(*args):
        raise ValueError('window broken')
    monkeypatch.setattr(m,'read_window',broken)
    with pytest.raises(RuntimeError,match='original'):
        with m.phase('train',1):
            raise RuntimeError('original')
    m.stop()
    assert 'window broken' in m.errors[0]

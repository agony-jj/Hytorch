"""Runner-owned resource sampling and immutable phase windows."""
from contextlib import contextmanager
import json
import math
from pathlib import Path
import time


class GPUMonitor:
    def __init__(self, run_id, gpu_ids, output_dir, sample_interval_s=0.2, *, factory=None):
        if not gpu_ids or len(set(gpu_ids)) != len(gpu_ids) or any(type(i) is not int or i < 0 for i in gpu_ids):
            raise ValueError('gpu_ids must be distinct logical CUDA indices')
        if not math.isfinite(sample_interval_s) or sample_interval_s <= 0:
            raise ValueError('invalid sample interval')
        if factory is None:
            from hytorch.training_monitor import TrainingMonitor
            factory = TrainingMonitor
        self.run_id, self.root = run_id, Path(output_dir)
        self.ids, self.interval, self.factory = gpu_ids, sample_interval_s, factory
        self.monitors, self.windows, self.errors = {}, [], []
        self.started = None
        self.stopped = False

    def start(self):
        if self.started is not None:
            raise RuntimeError('monitor session already started')
        self.root.mkdir(parents=True, exist_ok=True)
        self.started = time.perf_counter_ns()
        for gpu in self.ids:
            try:
                m = self.factory(enabled=True, gpu_index=gpu, sample_interval=self.interval,
                                 output_dir=self.root / str(gpu), timing=False, resources=True)
                self.monitors[gpu] = m
                m.start()
            except Exception as exc:
                self.errors.append(f'GPU {gpu}: {exc}')
        return self

    def elapsed(self):
        return (time.perf_counter_ns() - self.started) / 1e9

    def read_window(self, window_id, start, end, phase, epoch, complete=True):
        for old in self.windows:
            if old['payload']['window']['window_id'] == window_id:
                return json.loads(json.dumps(old))
        if self.started is None or not (0 <= start < end) or phase not in ('train','validation','test','warmup','other'):
            raise ValueError('invalid window')
        devices, events = [], set()
        for gpu in self.ids:
            m = self.monitors.get(gpu)
            rows = list(m.gpu_samples) if m else []
            rows = [r for r in rows if start <= (r['monotonic_ns']-self.started)/1e9 < end
                    and (r['monotonic_ns']-self.started)/1e9 + r.get('sample_collection_s',0) <= end]
            d = dict(gpu_id=gpu, sample_count=len(rows), valid_samples={}, errors=list(m.errors) if m else ['sampler unavailable'])
            for target, source in [('utilization_pct','gpu_utilization_pct'),('memory_used_bytes','gpu_used_bytes')]:
                vals = [r.get(source) for r in rows]
                vals = [v for v in vals if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and v >= 0 and (target != 'utilization_pct' or v <= 100)]
                d['valid_samples'][target] = len(vals)
                if vals:
                    d[target] = sum(vals)/len(vals) if target == 'utilization_pct' else int(max(vals))
                else:
                    d['errors'].append(f'{target}: no valid samples in window')
            counts = list(d['valid_samples'].values())
            d['quality'] = ('unavailable' if max(counts)==0 else 'insufficient' if min(counts)<2 else
                            'partial' if min(counts)<len(rows) else 'ok')
            for row in rows:
                if row.get('gpu_uuid'):
                    d['gpu_uuid'] = row['gpu_uuid']
                for key, value in json.loads(row.get('status_json','{}')).items():
                    if value != 'OK' and key in ('nvml','utilization','device_memory'):
                        d['errors'].append(f'{key}: {value}')
            d['errors'] = sorted(set(d['errors']))
            if d['quality'] != 'ok':
                events.add({'unavailable':'monitor_data_missing','insufficient':'monitor_window_insufficient','partial':'monitor_data_partial'}[d['quality']])
            if m is None or any(e.startswith('sampling:') for e in d['errors']):
                events.add('monitor_sampling_failed')
            devices.append(d)
        result = dict(status='succeeded', payload=dict(run_id=self.run_id,epoch=epoch,devices=devices,
                      window=dict(window_id=window_id,start_elapsed_s=start,end_elapsed_s=end,phase=phase,
                                  complete=complete,sample_interval_s=self.interval),events=sorted(events)),
                      events=sorted(events),error=None,mock=False)
        self.windows.append(result)
        return json.loads(json.dumps(result))

    @contextmanager
    def phase(self, name, epoch, synchronize=lambda: None):
        synchronize()
        start = self.elapsed()
        complete = False
        try:
            yield
            synchronize()
            complete = True
        finally:
            try:
                self.read_window(f'{name}-{len(self.windows)+1}',start,self.elapsed(),name,
                                 epoch if complete or name != 'train' else max(0,epoch-1),complete)
            except Exception as exc:
                self.errors.append(f'window collection: {exc}')

    def stop(self):
        if self.stopped:
            return
        self.stopped = True
        for gpu, m in self.monitors.items():
            try:
                m.stop()
            except Exception as exc:
                self.errors.append(f'GPU {gpu} cleanup: {exc}')
        self.root.mkdir(parents=True,exist_ok=True)
        (self.root/'windows.json').write_text(json.dumps(self.windows,indent=2,allow_nan=False),encoding='utf8')
        (self.root/'session.json').write_text(json.dumps(dict(run_id=self.run_id,errors=self.errors,
            window_count=len(self.windows),devices=self.ids),indent=2),encoding='utf8')

    def artifacts(self):
        return [dict(kind='monitor',path=str(p)) for p in sorted(self.root.rglob('*')) if p.is_file()]

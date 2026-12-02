"""Evaluate completed, synchronized, equal-work operator trials without an LLM."""
from copy import deepcopy
from dataclasses import dataclass
import math
import time
from .operator_optimization import canonical


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


@dataclass(frozen=True)
class EvaluationPolicy:
    window_epochs: int = 1
    delta: float = .02
    alpha: float = .2

    def __post_init__(self):
        if type(self.window_epochs) is not int or self.window_epochs < 1:
            raise ValueError('window_epochs must be positive')
        if not finite(self.delta) or not 0 <= self.delta < 1:
            raise ValueError('delta must be in [0,1)')
        if not finite(self.alpha) or not 0 < self.alpha <= 1:
            raise ValueError('alpha must be in (0,1]')


class CompletedTimer:
    """Runner supplies a device/stream synchronization function at both boundaries."""
    def __init__(self, synchronize, clock=time.perf_counter):
        self.synchronize, self.clock = synchronize, clock
        self.elapsed_s = None
        self.complete = False

    def __enter__(self):
        self.synchronize()
        self.started = self.clock()
        return self

    def __exit__(self, kind, error, traceback):
        if kind is None:
            self.synchronize()
            duration = self.clock() - self.started
            if not finite(duration) or duration <= 0:
                raise ValueError('invalid completed duration')
            self.elapsed_s, self.complete = duration, True
        return False


class StrategyEvaluator:
    def __init__(self, memory, policy=None):
        self.memory = memory
        self.policy = policy or EvaluationPolicy()

    def evaluate(self, selection_id, baseline, trial):
        from jsonschema import Draft202012Validator
        import json
        from pathlib import Path
        schema = json.loads((Path(__file__).resolve().parents[1] / 'contracts/evaluator/window.schema.json').read_text(encoding='utf8'))
        for window in (baseline, trial):
            Draft202012Validator(schema).validate(window)
            canonical(window)  # Reject NaN/infinity even when JSON Schema treats them as numbers.
        selected = self.memory.selection(selection_id)
        change = selected['change']
        if change is None:
            raise ValueError('cannot evaluate skip')
        expected = deepcopy(selected['context']['current_config'])
        before = deepcopy(expected)
        if expected.get(change['operator']) != change['before']:
            raise ValueError('selection has stale before value')
        expected[change['operator']] = change['after']
        reasons = []
        for window in (baseline, trial):
            if window['run_id'] != selected['run_id'] or window['context_key'] != selected['context_key']:
                raise ValueError('window does not belong to selection run/context')
        failed = any(w['execution_error'] is not None or not w['numerically_valid'] for w in (baseline,trial))
        unsafe = failed
        if failed: reasons.append('execution_or_numerical_failure')
        if trial['gpu_guard'] == 'collapse':
            failed = True
            reasons.append('gpu_utilization_collapse')
        if baseline['config'] != before or trial['config'] != expected:
            reasons.append('configuration_not_single_expected_change')
        if baseline['window_id'] == trial['window_id'] or baseline['end_epoch'] >= trial['start_epoch']:
            reasons.append('window_overlap_or_order')
        for label,w in (('baseline',baseline),('trial',trial)):
            if (w['workload']['batch_size'] != selected['context']['batch_size'] or
                w['workload']['worker_count'] != selected['context']['worker_count']):
                reasons.append(label+'_selection_workload_mismatch')
            if w['workload']['timing_scope'] != 'data_load_to_optimizer_completed':
                reasons.append(label+'_unsupported_timing_scope')
            if (not w['complete'] or w['end_epoch']-w['start_epoch']+1 != self.policy.window_epochs):
                reasons.append(label+'_incomplete_window')
            if not w['synchronized'] or not w['warmup_excluded'] or w['phase'] != 'train':
                reasons.append(label+'_invalid_timing_scope')
            if w['elapsed_s'] is None or w['elapsed_s'] <= 0:
                reasons.append(label+'_missing_duration')
            if not w['configuration_stable']:
                reasons.append(label+'_configuration_changed')
            if not w['correctness_verified']:
                reasons.append(label+'_correctness_unverified')
            if w['gpu_guard'] in ('missing','collapse') and not (label=='trial' and w['gpu_guard']=='collapse'):
                reasons.append(label+'_guard_unavailable')
        if baseline['workload'] != trial['workload']:
            reasons.append('workload_mismatch')
        if not trial['target_effective']:
            reasons.append('target_not_effective')
        if not trial['correctness_verified']:
            reasons.append('target_correctness_not_verified')
        reward = None
        status = 'failed' if failed else 'incomparable' if reasons else 'comparable'
        if status == 'comparable':
            reward = (baseline['elapsed_s']-trial['elapsed_s'])/baseline['elapsed_s']
            if not finite(reward):
                reward = None; status = 'incomparable'; reasons.append('reward_not_finite')
        decision = 'abort' if unsafe else 'keep' if status=='comparable' and reward>self.policy.delta else 'rollback'
        payload = dict(schema_version='2.0',selection_id=selection_id,evaluation_status=status,
            metric='completed_train_time_s',direction='minimize',before=baseline['elapsed_s'],
            after=trial['elapsed_s'],reward=reward,decision=decision,reasons=reasons,
            policy=dict(window_epochs=self.policy.window_epochs,delta=self.policy.delta,alpha=self.policy.alpha),
            baseline=deepcopy(baseline),trial=deepcopy(trial))
        return dict(status='succeeded',payload=payload,events=[],error=None,mock=False)

    def settle(self, evaluation, outcome):
        p = evaluation['payload']
        # Recompute rather than trusting a caller-mutated reward/decision.
        recomputed = self.evaluate(p['selection_id'],p['baseline'],p['trial'])
        if canonical(recomputed) != canonical(evaluation):
            raise ValueError('evaluation was modified or policy changed')
        allowed = {'keep': {'kept','aborted'}, 'rollback': {'rolled_back','rollback_failed','aborted'},
                   'abort': {'aborted','checkpoint_restored'}}
        if outcome not in allowed[p['decision']]:
            raise ValueError('outcome contradicts evaluation decision')
        status = p['evaluation_status']
        if outcome in ('rollback_failed','aborted','checkpoint_restored'):
            status='failed'
        return self.memory.record_feedback(p['selection_id'],status=status,
            reward=p['reward'] if status=='comparable' else None,alpha=self.policy.alpha,
            details=dict(evaluation=p,outcome=outcome))


class UtilizationGuard:
    """Optional per-device consecutive-drop check; missing data resets the streak."""
    def __init__(self, *, minimum=20., relative_drop=.5, absolute_drop=20., consecutive=3):
        if (not all(finite(x) for x in (minimum,relative_drop,absolute_drop)) or
            not 0<minimum<=100 or not 0<relative_drop<1 or not 0<absolute_drop<=100 or
            type(consecutive) is not int or consecutive<1):
            raise ValueError('invalid utilization guard thresholds')
        self.minimum,self.relative,self.absolute,self.k=minimum,relative_drop,absolute_drop,consecutive
        self.streaks={}

    def observe(self, device, baseline, observed, *, valid=True):
        if not valid or not all(finite(x) and 0<=x<=100 for x in (baseline,observed)) or baseline<self.minimum:
            self.streaks[device]=0
            return 'missing'
        drop=baseline-observed
        low=drop>self.absolute and drop/baseline>self.relative
        self.streaks[device]=self.streaks.get(device,0)+1 if low else 0
        return 'collapse' if self.streaks[device]>=self.k else 'ok'

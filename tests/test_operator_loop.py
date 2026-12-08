"""Real GPU execution with controlled timing for reproducible branch verification."""
import json
from pathlib import Path
import numpy as np
import pytest
from hytorch import cuda
from hytorch.backends.cuda.runtime import current_config
from autopilot.training_builder.train import load_training_config,build_training_program
from autopilot.training_runner import TrainingRunner
from autopilot.operator_loop import qualify


@pytest.fixture
def program(tmp_path):
    config=Path('runs/steering-final-check/config.json')
    if not config.exists() or not cuda.gpu_enable:
        pytest.skip('local steering acceptance data and GPU required')
    try:
        if not cuda.cp.cuda.runtime.getDeviceCount():pytest.skip('GPU required')
    except Exception:pytest.skip('GPU unavailable')
    c=load_training_config(config);c['training']['epochs']=4
    return build_training_program(c,run_dir=tmp_path/'run')


def test_real_loop_keep_rollback_and_context_cleanup(program,monkeypatch):
    import autopilot.operator_loop as loop
    times=iter([1.,.5,1.,1.5])
    class Timer:
        def __init__(self,sync):self.sync=sync
        def __enter__(self):self.sync();return self
        def __exit__(self,*exc):self.sync();self.elapsed_s=next(times)
    monkeypatch.setattr(loop,'CompletedTimer',Timer)
    before=current_config()
    result=TrainingRunner().run(program,dict(run_id='controlled-timer',gpu_monitor={'activation':'on'},
        operator_optimization={'activation':'on'},operator_optimization_mode='online',optimization_options={'gpu_guard':False}))
    assert result['status']=='succeeded',result['error']
    assert current_config()==before
    records=result['payload']['resource_optimization']['strategy_records']
    assert [r['outcome'] for r in records]==['kept','rolled_back']
    first=records[0]['proposal']['change']
    doc=json.loads((program.outputs.recorder.artifact_dir/'optimization/experiments.json').read_text())
    assert doc['accepted_config'][first['operator']]==first['after']
    assert not doc['memory_incomplete']
    assert len(doc['windows'])==4


def test_probe_preserves_rng_and_does_not_update_live_parameters(program):
    c=json.loads(program.outputs.recorder.config_path.read_text())
    state=np.random.get_state()
    before=[None if p.data is None else cuda.cp.asnumpy(p.data).copy() for p in program.model.params()]
    evidence=qualify(program,c)
    after=list(program.model.params())
    for initial,param in zip(before,after):
        if initial is None:assert param.data is None
        else:np.testing.assert_array_equal(initial,cuda.cp.asnumpy(param.data))
    assert np.array_equal(state[1],np.random.get_state()[1])
    assert evidence['pool']['observed_calls']==0
    assert len(evidence['matmul']['verified_targets'])>=2


def test_trial_failure_aborts_and_restores_context(program,monkeypatch):
    from autopilot.training_builder.loaders.outputs import ConfiguredTrainer
    original=ConfiguredTrainer.train_one_epoch
    def fail(self,loader,epoch=1):
        if epoch==2:raise FloatingPointError('injected trial numerical fault')
        return original(self,loader,epoch)
    monkeypatch.setattr(ConfiguredTrainer,'train_one_epoch',fail)
    before=current_config()
    r=TrainingRunner().run(program,dict(run_id='fault',gpu_monitor={'activation':'on'},
        operator_optimization={'activation':'on'},operator_optimization_mode='online',optimization_options={'gpu_guard':False}))
    assert r['status']=='failed' and 'injected' in r['error']
    assert current_config()==before
    doc=json.loads((program.outputs.recorder.artifact_dir/'optimization/experiments.json').read_text())
    assert doc['records'][0]['outcome']=='aborted'
    assert doc['records'][0]['evaluation']['payload']['reward'] is None

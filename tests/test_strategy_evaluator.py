from copy import deepcopy
import json
from pathlib import Path
import pytest
from autopilot.operator_optimization import OperatorMemory,OperatorSelector,context_key
from autopilot.strategy_evaluator import StrategyEvaluator,EvaluationPolicy,UtilizationGuard,CompletedTimer
from test_operator_selection import context,evidence


def setup(tmp_path,delta=.02):
    m=OperatorMemory(tmp_path/'memory.db'); c=context()
    sid=OperatorSelector(m,seed=1).select('test',c,evidence())['payload']['strategy_id']
    b=dict(window_id='base',run_id='test',context_key=context_key(c),start_epoch=1,end_epoch=1,
        complete=True,synchronized=True,warmup_excluded=True,configuration_stable=True,
        numerically_valid=True,target_effective=True,correctness_verified=True,phase='train',
        elapsed_s=100.,config=c['current_config'],execution_error=None,gpu_guard='disabled',
        workload=dict(samples=64,batches=16,batch_size=4,worker_count=1,data_signature='data',
            input_signature='fp32-shapes',training_config_signature='Adam-lr-fixed',
            timing_scope='data_load_to_optimizer_completed',validation_every=1))
    t=deepcopy(b);t.update(window_id='trial',start_epoch=2,end_epoch=2,elapsed_s=90.)
    change=m.selection(sid)['change'];t['config'][change['operator']]=change['after']
    return m,StrategyEvaluator(m,EvaluationPolicy(delta=delta)),sid,b,t


@pytest.mark.parametrize('elapsed,decision',[(90,'keep'),(100,'rollback'),(110,'rollback')])
def test_reward_and_settlement(tmp_path,elapsed,decision):
    m,e,sid,b,t=setup(tmp_path);t['elapsed_s']=elapsed
    r=e.evaluate(sid,b,t);p=r['payload']
    assert p['reward']==pytest.approx((100-elapsed)/100)
    assert p['decision']==decision and p['evaluation_status']=='comparable'
    assert not m.values(b['context_key'])
    outcome='kept' if decision=='keep' else 'rolled_back'
    assert e.settle(r,outcome)
    assert not e.settle(r,outcome)
    val=next(iter(m.values(b['context_key']).values()))
    assert val['q']==pytest.approx(.2*p['reward']) and val['n']==1


def test_exact_threshold(tmp_path):
    _,e,sid,b,t=setup(tmp_path,delta=.125);t['elapsed_s']=87.5
    assert e.evaluate(sid,b,t)['payload']['decision']=='rollback'


@pytest.mark.parametrize('field,value', [('complete',False),('synchronized',False),
    ('warmup_excluded',False),('configuration_stable',False),('target_effective',False),
    ('correctness_verified',False),('gpu_guard','missing'),('elapsed_s',None),
    ('phase','validation'),('start_epoch',1),('end_epoch',3)])
def test_incomparable(tmp_path,field,value):
    m,e,sid,b,t=setup(tmp_path);t[field]=value
    r=e.evaluate(sid,b,t)
    assert r['payload']['evaluation_status']=='incomparable' and r['payload']['reward'] is None
    e.settle(r,'rolled_back')
    assert not m.values(b['context_key'])
    assert not m.disabled('test',b['context_key'])


def test_workload_and_extra_config_change(tmp_path):
    _,e,sid,b,t=setup(tmp_path)
    t['workload']['samples']=60;t['config']['conv']='direct'
    p=e.evaluate(sid,b,t)['payload']
    assert 'workload_mismatch' in p['reasons']
    assert 'configuration_not_single_expected_change' in p['reasons']


@pytest.mark.parametrize('field,value,decision,outcome',[
    ('numerically_valid',False,'abort','aborted'),
    ('execution_error','CUDA fault','abort','checkpoint_restored'),
    ('gpu_guard','collapse','rollback','rolled_back')])
def test_failure(tmp_path,field,value,decision,outcome):
    m,e,sid,b,t=setup(tmp_path);t[field]=value
    r=e.evaluate(sid,b,t)
    assert r['payload']['evaluation_status']=='failed'
    assert r['payload']['decision']==decision and r['payload']['reward'] is None
    e.settle(r,outcome)
    assert not m.values(b['context_key']) and m.disabled('test',b['context_key'])


def test_invalid_input_and_tampering(tmp_path):
    _,e,sid,b,t=setup(tmp_path)
    invalid=deepcopy(t);invalid['elapsed_s']=float('nan')
    with pytest.raises(ValueError):e.evaluate(sid,b,invalid)
    invalid=deepcopy(t);invalid['run_id']='different'
    with pytest.raises(ValueError):e.evaluate(sid,b,invalid)
    r=e.evaluate(sid,b,t)
    with pytest.raises(ValueError):e.settle(r,'rolled_back')
    r['payload']['reward']=.9
    with pytest.raises(ValueError):e.settle(r,'kept')


def test_guard_streak_and_missing():
    g=UtilizationGuard(consecutive=2)
    assert g.observe('gpu0',80,20)=='ok'
    assert g.observe('gpu1',80,20)=='ok'
    assert g.observe('gpu0',80,None)=='missing'
    assert g.observe('gpu0',80,20)=='ok'
    assert g.observe('gpu0',80,20)=='collapse'
    assert g.observe('gpu0',10,0)=='missing'
    assert g.observe('gpu0',80,60)=='ok'


def test_completed_timer():
    calls=[];clock=iter([10.,13.])
    with CompletedTimer(lambda:calls.append('sync'),lambda:next(clock)) as t:
        calls.append('work')
    assert calls==['sync','work','sync'] and t.complete and t.elapsed_s==3
    with pytest.raises(RuntimeError):
        with CompletedTimer(lambda:None) as failed:raise RuntimeError('training failure')
    assert not failed.complete and failed.elapsed_s is None


def test_output_schemas(tmp_path):
    from jsonschema import Draft202012Validator
    from referencing import Registry,Resource
    root=Path(__file__).resolve().parents[1]/'contracts';registry=Registry()
    for path in root.rglob('*.schema.json'):
        registry=registry.with_resource(path.as_uri(),Resource.from_contents(json.loads(path.read_text(encoding='utf-8-sig'))))
    p=root/'evaluator/output.schema.json';s=json.loads(p.read_text(encoding='utf8'));s['$id']=p.as_uri()
    v=Draft202012Validator(s,registry=registry)
    _,e,sid,b,t=setup(tmp_path)
    for changes in ({},{'complete':False},{'execution_error':'failed'}):
        trial=dict(t,**changes);v.validate(e.evaluate(sid,b,trial))

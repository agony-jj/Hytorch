import json
import math
import pytest
from autopilot.operator_optimization import (OperatorMemory,OperatorSelector,context_key,
    filter_candidates,configuration_change,action_key)
from hytorch.backends.cuda.runtime import current_config,backend,dispatch_stats


def context():
    with backend():
        return dict(hardware='test-gpu',framework_version='test',operator_version='abi1-test',
            model_structure=['Linear','ReLU'],input_spec=[4,8],batch_size=4,precision='float32',
            optimizer='Adam',worker_count=1,current_config=current_config())


def evidence():
    return dict(gpu_fp32=True,library_ready=True,first_order=True,symbols=['hy_gemm'],
        matmul=dict(observed_calls=3,geometry_valid=True,verified_targets=['cupy','basic','blocked','shared']))


def test_filter_and_cold_start(tmp_path):
    c=context(); e=evidence()
    m=OperatorMemory(tmp_path/'history.db'); s=OperatorSelector(m,seed=1)
    r=s.select('run',c,e)
    record=m.selection(r['payload']['strategy_id'])
    assert len(record['candidates'])==3
    assert all(x['probability']==pytest.approx(1/3) for x in record['candidates'])
    assert {x['change']['operator'] for x in record['candidates']}=={'matmul'}
    assert record['context']==c
    assert OperatorMemory(m.path).selection(record['selection_id'])==record
    e['symbols']=[]
    assert not filter_candidates(c['current_config'],e)[0]


def test_feedback_idempotence_and_preference(tmp_path):
    m=OperatorMemory(tmp_path/'history.db'); s=OperatorSelector(m,tau=.1,epsilon=.2,seed=3)
    c=context(); r=s.select('run',c,evidence()); sid=r['payload']['strategy_id']
    assert m.record_feedback(sid,status='comparable',reward=.5,alpha=.5)
    assert not m.record_feedback(sid,status='comparable',reward=.5,alpha=.5)
    with pytest.raises(ValueError): m.record_feedback(sid,status='comparable',reward=.4)
    vals=m.values(context_key(c)); a=action_key(r['payload']['change'])
    assert vals[a]==dict(q=.25,n=1)
    next_r=s.select('run',c,evidence()); doc=m.selection(next_r['payload']['strategy_id'])
    assert sum(x['probability'] for x in doc['candidates'])==pytest.approx(1)
    best=next(x for x in doc['candidates'] if action_key(x['change'])==a)
    assert best['probability']>1/3
    assert all(x['probability']>=.2/3 for x in doc['candidates'])


def test_invalid_feedback_disable_and_context_isolation(tmp_path):
    m=OperatorMemory(tmp_path/'history.db'); s=OperatorSelector(m,seed=1); c=context()
    r=s.select('one',c,evidence()); sid=r['payload']['strategy_id']
    m.record_feedback(sid,status='failed',details={'error':'probe failed'})
    assert not m.values(context_key(c))
    r2=s.select('one',c,evidence())
    assert len(m.selection(r2['payload']['strategy_id'])['candidates'])==2
    r3=s.select('two',c,evidence())
    assert len(m.selection(r3['payload']['strategy_id'])['candidates'])==3
    m.record_feedback(r3['payload']['strategy_id'],status='incomparable')
    assert not m.values(context_key(c))
    with pytest.raises(ValueError): m.record_feedback(r2['payload']['strategy_id'],status='failed',reward=0)
    with pytest.raises(ValueError): m.record_feedback(r2['payload']['strategy_id'],status='comparable',reward=math.nan)


def test_snapshot_and_exception_restoration():
    original=current_config()
    with backend(conv='direct'):
        before=current_config()
        with pytest.raises(RuntimeError):
            with configuration_change(before,dict(operator='matmul',before='cupy',after='shared')) as trial:
                assert current_config()['conv']=='direct'
                assert current_config()['matmul']=='shared'
                assert before['matmul']=='cupy'
                raise RuntimeError('stop')
        assert current_config()==before
    assert current_config()==original
    with pytest.raises(ValueError):
        with configuration_change({'matmul':'cupy'},dict(operator='matmul',before='cupy',after='basic')): pass


def test_skip_and_reject_invalid_params(tmp_path):
    m=OperatorMemory(tmp_path/'history.db')
    r=OperatorSelector(m).select('run',context(),{})
    assert r['payload']['action']=='skip' and r['events'][0].startswith('selection_record:')
    for kw in [dict(tau=0),dict(epsilon=2),dict(tau=math.nan)]:
        with pytest.raises(ValueError): OperatorSelector(m,**kw)


def test_linear_source_counter():
    import numpy as np
    from hytorch import functions as F
    before=dispatch_stats()
    F.linear(np.ones((2,3),np.float32),np.ones((3,1),np.float32))
    assert dispatch_stats().get('path_linear_default',0)==before.get('path_linear_default',0)+1


def test_eight_donkey_candidates_and_context_change(tmp_path):
    c=context(); e=evidence()
    e['symbols']=['hy_gemm','hy_conv','hy_im2col','hy_conv_pack','hy_col2im','hy_relu_backward']
    for op,targets in [('conv',['direct','im2col']),('col2im',['native']),('dweight',['packed']),('relu_backward',['fused'])]:
        e[op]=dict(observed_calls=5,geometry_valid=True,verified_targets=targets)
    a,_=filter_candidates(c['current_config'],e)
    assert len(a)==8 and not any(x['operator'] in ('pool','SGD.backend') for x in a)
    old=context_key(c); c['current_config']['conv']='direct'
    assert context_key(c)!=old
    a,_=filter_candidates(c['current_config'],e)
    assert not any(x['operator']=='conv' and x['after']=='direct' for x in a)


def test_schema_compatibility(tmp_path):
    from pathlib import Path
    from jsonschema import Draft202012Validator
    from referencing import Registry,Resource
    root=Path(__file__).resolve().parents[1]/'contracts'
    registry=Registry()
    for p in root.rglob('*.schema.json'):
        registry=registry.with_resource(p.as_uri(),Resource.from_contents(json.loads(p.read_text(encoding='utf-8-sig'))))
    p=root/'operator_optimization/output.schema.json'
    schema=json.loads(p.read_text(encoding='utf8'));schema['$id']=p.as_uri()
    v=Draft202012Validator(schema,registry=registry)
    s=OperatorSelector(OperatorMemory(tmp_path/'history.db'))
    v.validate(s.select('test',context(),evidence()))
    v.validate(s.select('test',context(),{}))

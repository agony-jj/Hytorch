import json
from autopilot.master import Master
from test_autopilot import FakeModel,semantics,requested
from test_benchmark_extraction import FixedModel,_context,_semantics
from autopilot.benchmark import run_benchmark


def test_requested_optimizer_automatically_enables_dependency():
    model=FakeModel(semantics(modules={'operator_optimization':requested('算子优化',['算子优化'])}))
    r=Master(model).analyze('CNN训练并进行算子优化',default_policy='allowed')
    assert r['status']=='ready'
    assert r['modules']['gpu_monitor']['activation']=='on'


def test_explicit_monitor_denial_remains_conflict():
    model=FakeModel(semantics(modules={'operator_optimization':requested('算子优化',['算子优化']),
        'gpu_monitor':requested('关闭监控',['关闭监控'],request='negated')}))
    r=Master(model).analyze('训练CNN，算子优化，关闭监控',default_policy='allowed')
    assert r['status']=='needs_more_info'
    assert '冲突' in r['clarification']['message']


def test_benchmark_defaults_after_unsupported_metric_retry():
    bad=_semantics({'dataset':{'source':{'type':'MNIST'}},'metrics':[{'type':'accuracy','params':{}}]},
        {'dataset':['MNIST'],'metrics':[]})
    good=_semantics({'dataset':{'source':{'type':'MNIST'}}},{'dataset':['MNIST']})
    model=FixedModel(bad,good)
    r=run_benchmark(_context('用MNIST训练CNN'),model)
    assert r['status']=='succeeded'
    assert r['payload']['metrics']==[{'type':'accuracy','params':{}}]
    assert 'default_policy' not in json.loads(model.calls[0][1]['content'])
    assert '删除对应' in model.calls[1][-1]['content']


def test_default_choice_is_not_supplement(monkeypatch):
    import autopilot.__main__ as cli
    seen=[]
    class DummyMaster:
        def __init__(self,*args):pass
        def analyze(self,text,supplements,policy):
            seen.append((list(supplements),policy))
            if policy=='allowed':return {'status':'ready'}
            return {'status':'needs_more_info','clarification':dict(message='补充或默认',affected_modules=['benchmark'],missing_aspects=['指标'])}
    monkeypatch.setattr(cli,'Master',DummyMaster)
    monkeypatch.setattr(cli,'DeepSeekModel',lambda key:object())
    monkeypatch.setenv('DEEPSEEK_API_KEY','test')
    monkeypatch.setattr('sys.argv',['autopilot','--master-only'])
    answers=iter(['训练CNN','采用默认配置'])
    monkeypatch.setattr('builtins.input',lambda prompt:next(answers))
    assert cli.main()==0
    assert seen==[([], 'undecided'),([], 'allowed')]


def test_real_ready_permission_gate(monkeypatch,tmp_path):
    import autopilot.__main__ as cli
    import autopilot.real_workflow as real
    seen=[]
    class DummyMaster:
        def __init__(self,*args):pass
        def analyze(self,text,supplements,policy):
            seen.append((list(supplements),policy));return {'status':'ready'}
    monkeypatch.setattr(cli,'Master',DummyMaster)
    monkeypatch.setattr(cli,'DeepSeekModel',lambda key:object())
    monkeypatch.setenv('DEEPSEEK_API_KEY','test')
    monkeypatch.setattr('sys.argv',['autopilot','--real','--run-dir',str(tmp_path/'run')])
    monkeypatch.setattr(real,'execute_real',lambda *args,**kw:dict(status='succeeded'))
    answers=iter(['训练CNN，其余采用默认配置','d'])
    monkeypatch.setattr('builtins.input',lambda prompt:next(answers))
    assert cli.main()==0
    assert seen==[([], 'undecided'),([], 'allowed')]


def test_cli_explicit_default_permission(monkeypatch,tmp_path):
    import autopilot.__main__ as cli
    import autopilot.real_workflow as real
    policies=[]
    class DummyMaster:
        def __init__(self,*args):pass
        def analyze(self,text,supplements,policy):
            policies.append(policy);return {'status':'ready'}
    monkeypatch.setattr(cli,'Master',DummyMaster)
    monkeypatch.setattr(cli,'DeepSeekModel',lambda key:object())
    monkeypatch.setenv('DEEPSEEK_API_KEY','test')
    monkeypatch.setattr('sys.argv',['autopilot','--real','--run-dir',str(tmp_path/'run'),'--default-policy','allowed'])
    monkeypatch.setattr(real,'execute_real',lambda *args,**kw:dict(status='succeeded'))
    answers=iter(['训练CNN，其余采用默认配置'])
    monkeypatch.setattr('builtins.input',lambda prompt:next(answers))
    assert cli.main()==0
    assert policies==['allowed']

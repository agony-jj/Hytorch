import json
import numpy as np
import pytest
from PIL import Image
from autopilot.master import Master
from autopilot.real_workflow import execute_real


class Model:
    def complete(self,messages):
        if '语义提取器' in messages[0]['content']:
            return json.dumps(dict(primary_intent='train',summary='小车转向回归训练',modules={},missing=[]))
        return json.dumps(dict(config_patch=dict(runtime=dict(device='cpu'),training=dict(epochs=1),
            model=dict(type='sequential',layers=[dict(type='Conv2d',params=dict(out_channels=2,kernel_size=3,stride=8)),
                dict(type='relu',params={}),dict(type='flatten',params={}),dict(type='Linear',params=dict(out_size=1))])),unresolved=[]))


@pytest.fixture
def requirements(tmp_path):
    data=tmp_path/'frames';data.mkdir()
    for i in range(14):Image.fromarray(np.full((120,160,3),i*10,dtype=np.uint8)).save(data/f'{i}_{i/20:.4f}.jpg')
    split=tmp_path/'split.json'
    split.write_text(json.dumps(dict(schema_version='1.0',guard_frames=2,segments=[
        dict(segment_id=name,recording_id='record',split=name,start_frame=a,end_frame_exclusive=b)
        for name,a,b in [('train',0,6),('validation',8,10),('test',12,14)]])))
    return dict(task=dict(type='steering_regression'),dataset=dict(source=dict(type='UdacityCenterFrames',params=dict(data_dir=str(data))),split=dict(type='driving_segment_manifest',path=str(split))))


def test_real_scheduler_success(tmp_path,requirements):
    model=Model();master=Master(model).analyze('训练CNN用于小车转向回归，采用默认设置',[],'allowed')
    r=execute_real(master,model,run_dir=tmp_path/'run',benchmark_requirements=requirements)
    assert r['status']=='succeeded',r
    assert not r['report_input']['task']['mock']
    assert r['report_input']['training']['completed_epochs']==1
    assert r['report_input']['configuration']['training']['runtime']['distributed_config']=={'mode':'single'}
    assert (tmp_path/'run/report/report.md').exists()
    assert [c['node_id'] for c in r['calls']]==['benchmark','training_builder','training_build','training_runner','reporter']


def test_real_scheduler_failure_report(tmp_path,requirements):
    model=Model();master=Master(model).analyze('训练CNN用于小车转向回归，采用默认设置',[],'allowed')
    requirements['dataset']['source']['params']['data_dir']=str(tmp_path/'absent')
    r=execute_real(master,model,run_dir=tmp_path/'run',benchmark_requirements=requirements)
    assert r['status']=='failed'
    assert r['report'] and r['report']['content']
    assert (tmp_path/'run/workflow.json').exists()
    assert any(c['status']=='failed' for c in r['calls'])


def test_unsupported_ps_explicit(tmp_path):
    from autopilot.real_workflow import RealModules
    adapter=RealModules(Model(),tmp_path)
    with pytest.raises(ValueError,match='单卡'):
        adapter.ps_training(dict(module_context='使用8张卡分布式训练'))
    assert adapter.ps_training(dict(module_context='单卡单进程'))['payload']['distributed_config']=={'mode':'single'}


def test_runner_failure_still_reports(tmp_path,requirements):
    class FailedRunner:
        def run(self,program,controls):
            return dict(status='failed',payload=dict(training=dict(status='failed',completed_epochs=0),
                resource_optimization=dict(status='not_enabled'),artifacts=[]),events=[],error='injected runner failure',mock=False)
    model=Model();master=Master(model).analyze('训练CNN用于小车转向回归，采用默认设置',[],'allowed')
    r=execute_real(master,model,run_dir=tmp_path/'run',benchmark_requirements=requirements,runner=FailedRunner())
    assert r['status']=='failed' and r['report_input']['training']['reason']=='injected runner failure'
    assert 'injected runner failure' in r['report']['content']


def test_single_ps_node(tmp_path,requirements):
    class SingleModel(Model):
        def complete(self,messages):
            value=super().complete(messages)
            if '语义提取器' in messages[0]['content']:
                obj=json.loads(value);obj['modules']['ps_training']=dict(request='requested',
                    context_summary='单卡单进程',evidence=['单卡单进程'],trigger=None)
                value=json.dumps(obj)
            return value
    model=SingleModel();master=Master(model).analyze('单卡单进程训练CNN用于小车转向回归，采用默认设置',[],'allowed')
    r=execute_real(master,model,run_dir=tmp_path/'run',benchmark_requirements=requirements)
    assert r['status']=='succeeded',r
    assert any(c['node_id']=='ps_training' and c['status']=='succeeded' for c in r['calls'])
    assert r['report_input']['configuration']['distributed_config']=={'mode':'single'}

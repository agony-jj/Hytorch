import json
import pytest
from autopilot.reporter import generate_report,validate


def materials():
    return dict(task=dict(run_id='report-test',description='Train CNN',mock=False),
        execution=dict(status='succeeded',calls=[dict(node_id='training_runner',status='succeeded')]),
        configuration=dict(status='complete',training=dict(model='CNN',api_key='do-not-write')),
        training=dict(status='completed',completed_epochs=2,metrics=dict(loss=.125)),
        resource_optimization=dict(status='not_enabled'),artifacts=[])


class Model:
    def complete(self,messages):
        assert 'do-not-write' not in str(messages)
        return json.dumps(dict(summary_fact_ids=['F1','F4','F5']))


def test_grounded_report(tmp_path):
    r=generate_report(materials(),Model(),output_dir=tmp_path/'report')
    validate('reporter/output.schema.json',r)
    assert 'llm_grounded' in r['payload']['content']
    assert '| loss | 0.125 |' in r['payload']['content']
    assert 'do-not-write' not in r['payload']['content']
    assert materials()['configuration']['training']['api_key']=='do-not-write'
    assert len(list((tmp_path/'report').iterdir()))==5


@pytest.mark.parametrize('reply',[None,'invalid','{"summary_fact_ids":["invented"]}',
    '{"summary_fact_ids":["F1","F1"]}','{"summary_fact_ids":["F1"],"advice":"invent"}'])
def test_model_failure_fallback(tmp_path,reply):
    class Broken:
        def complete(self,messages):
            if reply is None:raise RuntimeError('do-not-leak-provider-error')
            return reply
    r=generate_report(materials(),Broken(),output_dir=tmp_path/'report')
    assert r['status']=='succeeded' and r['events']==['report_template_fallback']
    assert 'do-not-leak' not in r['payload']['content']
    assert json.loads((tmp_path/'report/generation.json').read_text(encoding='utf8'))['mode']=='template'


def test_failed_training_and_missing_fields(tmp_path):
    m=materials();m['execution'].update(status='failed',reason='training stopped')
    m['execution']['calls']=[dict(node_id='training_runner',status='failed',error='OOM')]
    m['training']=dict(status='failed',reason='OOM')
    r=generate_report(m,output_dir=tmp_path/'report')
    assert r['status']=='succeeded' and 'OOM' in r['payload']['content']
    assert '未提供指标' in r['payload']['content']


def test_invalid_input_no_output(tmp_path):
    with pytest.raises(Exception):generate_report({},output_dir=tmp_path/'report')
    assert not (tmp_path/'report').exists()


def test_no_overwrite(tmp_path):
    generate_report(materials(),output_dir=tmp_path/'report')
    with pytest.raises(ValueError):generate_report(materials(),output_dir=tmp_path/'report')


def test_report_includes_the_selected_execution_plan(tmp_path):
    m = materials()
    m["resource_optimization"] = {
        "status": "completed",
        "execution_plan": {
            "baseline_plan": "cupy",
            "selected_plan": "native",
            "search_seconds": 1.25,
            "reason": "estimated training savings cover selection cost",
        },
    }
    m["training"]["metrics"]["runner_end_to_end_seconds"] = 8.0
    report = generate_report(m, output_dir=tmp_path / "report")
    assert "正式训练前选择了 native" in report["payload"]["content"]
    assert "runner_end_to_end_seconds" in report["payload"]["content"]

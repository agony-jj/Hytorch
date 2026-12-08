"""Grounded experiment reports with optional DeepSeek fact selection."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

from jsonschema import Draft202012Validator,ValidationError
from referencing import Registry, Resource
from .reporter_legacy import mock_reporter, validate_report

CONTRACTS = Path(__file__).resolve().parents[1] / 'contracts'
SECRET_KEYS = {'api_key','apikey','authorization','access_token','password','secret','token'}


def sanitize(value):
    if isinstance(value,dict):
        return {k:('[REDACTED]' if k.lower() in SECRET_KEYS else sanitize(v)) for k,v in value.items()}
    if isinstance(value,list):return [sanitize(v) for v in value]
    return value


def validate(name,value):
    registry=Registry()
    for path in CONTRACTS.rglob('*.schema.json'):
        registry=registry.with_resource(path.as_uri(),Resource.from_contents(json.loads(path.read_text(encoding='utf-8-sig'))))
    path=CONTRACTS/name
    schema=json.loads(path.read_text(encoding='utf8'));schema['$id']=path.as_uri()
    Draft202012Validator(schema,registry=registry).validate(value)
    json.dumps(value,allow_nan=False)


def facts(materials):
    t,e,c,r,o=(materials[k] for k in ('task','execution','configuration','training','resource_optimization'))
    lines=[f"任务：{t['description']}",f"实验执行状态：{e['status']}。训练状态：{r['status']}。",
           f"运行数据类型：{'模拟' if t['mock'] else '真实'}。配置状态：{c['status']}。"]
    if 'completed_epochs' in r:lines.append(f"已完成训练轮数：{r['completed_epochs']}。")
    if plan := o.get("execution_plan"):
        lines.append(f"正式训练前选择了 {plan['selected_plan']}，起点为 {plan['baseline_plan']}，"
                     f"选择耗时 {plan['search_seconds']:.3f} 秒。")
    for key,value in sorted(r.get('metrics',{}).items()):lines.append(f"指标 {key}：{value}。")
    for call in e['calls']:
        lines.append(f"模块 {call['node_id']}：{call['status']}。"+(f"原因：{call['error']}" if call.get('error') else ''))
    for key in ('reason',):
        if e.get(key):lines.append(f"执行说明：{e[key]}")
        if r.get(key):lines.append(f"训练说明：{r[key]}")
    lines.append(f"监控与优化状态：{o['status']}。")
    for record in o.get('strategy_records',[]):
        change=record['proposal']['change'];ev=record['evaluation']
        lines.append(f"轮次 {record['epoch']}，{change['operator']} 从 {change['before']} 改为 {change['after']}；"
                     f"奖励 {ev.get('reward')}；实际处置 {record['outcome']}。")
    if o.get('memory_incomplete'):lines.append('优化历史记录不完整。')
    if o.get('monitor_errors'):lines.append('监控记录存在错误，详见监控与优化材料。')
    if not r.get('metrics'):lines.append('本次未提供训练指标。')
    if not c.get('selection_reason'):lines.append('本次未提供配置选择依据。')
    if o.get('strategy_records'):lines.append('优化收益来自局部窗口测量，不能据此确认稳定加速。')
    return {f'F{i+1}':v for i,v in enumerate(lines)}


def render(materials, fact_map, selected, mode, warning):
    sections=[f"# 实验报告：{materials['task']['run_id']}",
              f"报告生成方式：{mode}。"+(f"说明：{warning}。" if warning else ''),
              '## 执行摘要\n\n'+'\n\n'.join(fact_map[k] for k in selected)]
    titles={'task':'任务','execution':'模块调用与异常','configuration':'实际配置与选择依据',
            'training':'训练结果','resource_optimization':'监控与优化','artifacts':'产物索引'}
    for key,title in titles.items():
        value=materials[key]
        if key=='training':
            rows=['| 指标 | 实际值 |','| --- | --- |']
            rows += [f"| {k.replace('|','/')} | {v} |" for k,v in sorted(value.get('metrics',{}).items())]
            sections.append(f'## {title}\n\n状态：{value["status"]}\n\n'+('\n'.join(rows) if len(rows)>2 else '未提供指标。'))
        else:
            # A long fence prevents ordinary task text from closing the block.
            text=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)
            fence='`'*(max([len(s) for s in text.split() if set(s)=={'`'}] or [2])+4)
            sections.append(f'## {title}\n\n{fence}json\n{text}\n{fence}')
    return '\n\n'.join(sections)+'\n'


def generate_report(materials, model=None, *, output_dir):
    """Report success is independent from experiment success; invalid input raises."""
    validate('reporter/input.schema.json',materials)
    clean=sanitize(deepcopy(materials)); fact_map=facts(clean)
    mode='template';warning='未启用模型总结';selected=list(fact_map)[:12]
    if model is not None:
        try:
            # The LLM selects salient verified facts and their order. It cannot
            # insert fabricated figures, recommendations or unsupported claims.
            bounded={k:v[:1500] for k,v in list(fact_map.items())[:200]}
            reply=model.complete([{'role':'system','content':
                '你是实验报告总结器。仅从事实表选择重要事实及顺序，不添加建议或事实。'
                '优先保留失败、异常、真实/模拟状态和主要结果。返回 JSON：'
                '{"summary_fact_ids":["F1",...] }，选择1至12个不同的已有ID。'},
                {'role':'user','content':json.dumps(bounded,ensure_ascii=False)}])
            answer=json.loads(reply)
            ids=answer.get('summary_fact_ids')
            if set(answer)!={'summary_fact_ids'} or not isinstance(ids,list) or not 1<=len(ids)<=12 or any(not isinstance(i,str) or i not in bounded for i in ids) or len(set(ids))!=len(ids):
                raise ValueError('invalid fact selection')
            selected=list(dict.fromkeys(['F2','F3']+ids));mode='llm_grounded';warning=None
        except Exception as exc:
            warning='模型总结不可用，已生成基础报告（'+type(exc).__name__+'）'
    text=render(clean,fact_map,selected,mode,warning)
    result=dict(status='succeeded',payload=dict(run_id=clean['task']['run_id'],format='markdown',content=text),
                events=['report_template_fallback'] if mode=='template' else [],error=None,mock=False)
    validate('reporter/output.schema.json',result)
    directory=Path(output_dir)
    if directory.exists() and any(directory.iterdir()):raise ValueError('report output_dir must be empty')
    directory.mkdir(parents=True,exist_ok=True)
    for name,value in [('materials.json',clean),('facts.json',fact_map),('result.json',result),
                       ('generation.json',dict(mode=mode,warning=warning,summary_fact_ids=selected))]:
        (directory/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    (directory/'report.md').write_text(text,encoding='utf8')
    return result


def main():
    parser=argparse.ArgumentParser(description='Generate a grounded experiment report')
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--offline',action='store_true')
    args=parser.parse_args()
    try:
        model=None
        if not args.offline and os.environ.get('DEEPSEEK_API_KEY'):
            from .deepseek import DeepSeekModel
            model=DeepSeekModel(os.environ['DEEPSEEK_API_KEY'])
        generate_report(json.loads(args.input.read_text(encoding='utf-8-sig')),model,output_dir=args.output_dir)
        print(str(args.output_dir/'report.md'))
        return 0
    except (ValueError,OSError,ValidationError) as exc:
        print(type(exc).__name__+': report generation failed')
        return 1


if __name__=='__main__':raise SystemExit(main())

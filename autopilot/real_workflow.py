"""Real module adapters for the fixed Scheduler graph; single-process MVP."""
from copy import deepcopy
import json
import re
from pathlib import Path
from uuid import uuid4
from .benchmark import run_benchmark
from .training_builder.configuration import ConfigurationBuilder
from .training_builder.train import build_training_program
from .training_runner import TrainingRunner
from .reporter import generate_report,validate


def success(payload):
    return dict(status='succeeded',payload=payload,events=[],error=None,mock=False)


class RealModules:
    is_mock=False

    def __init__(self,model,run_dir,*,report_model=None):
        self.model,self.root,self.report_model=model,Path(run_dir),report_model
        self.configuration=None;self.configuration_sources={}

    def benchmark(self,ctx):
        return run_benchmark(ctx,self.model)

    def training_builder(self,ctx):
        if getattr(self,'unsupported',[]):raise ValueError('; '.join(self.unsupported))
        draft=ConfigurationBuilder(self.model).draft(ctx)
        self.configuration=draft.finalize()
        self.configuration_sources=draft.sources
        c=self.configuration;b=ctx['upstream']['benchmark']
        payload=dict(task=b['task'],model=dict(name=c['model'].get('name',c['model']['type'])),
            data=dict(sample_dtype='float32'),training=dict(global_batch_size=c['dataloader']['train']['batch_size'],precision=c['runtime']['precision']))
        validate('training_builder/output.schema.json',success(payload))
        return success(payload)

    def ps_training(self,ctx):
        # Initial PS integration never claims to have run a distributed job.
        text=ctx['module_context']
        if any(x in text for x in ('多卡','多服务器','分布式','参数服务器')) or any(int(n)>1 for n in re.findall(r'(\d+)\s*(?:张卡|张GPU|个worker)',text,re.I)):
            raise ValueError('初版不执行多卡或分布式训练，请确认改为单卡单进程')
        if not any(x in text for x in ('单卡','单进程','single')):
            raise ValueError('初版仅支持单卡单进程。分布式请求需重新确认采用单卡；不会静默降级。')
        payload=dict(distributed_config=dict(mode='single'),selection_reason='初版明确采用单卡单进程，无 PS 通信和多 Worker 执行。')
        validate('ps_training/output.schema.json',success(payload))
        return success(payload)

    def training_build(self,ctx):
        if self.configuration is None:raise ValueError('configuration unavailable')
        ps=ctx['upstream'].get('ps_training')
        if ps and ps['distributed_config']['mode']!='single':raise ValueError('multi-worker execution unsupported')
        self.configuration['runtime']['distributed_config']={'mode':'single'}
        return build_training_program(self.configuration,run_dir=self.root/'training')

    def reporter(self,materials):
        return generate_report(materials,self.report_model,output_dir=self.root/'report')


def execute_real(master,model,*,run_dir,report_model=None,benchmark_requirements=None,runner=None):
    from .module_scheduler import execute
    from .workflow import build_graph
    build_graph(master)
    root=Path(run_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('run_dir must be new or empty')
    root.mkdir(parents=True,exist_ok=True)
    (root/'master.json').write_text(json.dumps(master,ensure_ascii=False,indent=2),encoding='utf8')
    modules=RealModules(model,root,report_model=report_model)
    modules.unsupported=[]
    if master['modules']['transfer_learning']['activation']!='off':
        modules.unsupported.append('初版尚未支持迁移学习，请确认取消此要求')
    if any(master['modules'][n]['activation']=='conditional' for n in ('gpu_monitor','operator_optimization')):
        modules.unsupported.append('初版监控和优化需在训练开始前明确启用，暂不支持按训练事件动态启用')
    workflow=execute(master,modules,runner=runner or TrainingRunner(),run_id=uuid4().hex,
                     benchmark_requirements=benchmark_requirements)
    (root/'workflow.json').write_text(json.dumps(workflow,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    if modules.configuration:
        (root/'configuration_sources.json').write_text(json.dumps(modules.configuration_sources,ensure_ascii=False,indent=2),encoding='utf8')
    return workflow

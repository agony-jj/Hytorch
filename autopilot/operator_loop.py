"""Single-device operator experiments owned by a real TrainingRunner."""
from copy import deepcopy
import hashlib
import json
import random
from pathlib import Path
import numpy as np
from hytorch import cuda,test_mode
from hytorch.backends.cuda import runtime as rt
from hytorch.callbacks import Callback
from .operator_optimization import OperatorMemory,OperatorSelector,canonical,context_key
from .strategy_evaluator import StrategyEvaluator,EvaluationPolicy,CompletedTimer,UtilizationGuard


def digest(x):
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def effective(op,target,counts):
    if op=='matmul':
        suffix='default' if target=='cupy' else target
        return counts.get('path_linear_'+suffix,0)+counts.get('path_matmul_'+suffix+'_forward',0)>0
    key={'conv':'conv_'+target,'pool':'pool_native','col2im':'col2im_native',
         'dweight':'dweight_packed','relu_backward':'relu_backward_fused'}[op]
    if target in ('cupy','original'):
        return counts.get('path_'+op+('_cupy' if op=='dweight' else '_default'),0)>0
    return counts.get(key,0)>0


def delta(before):
    return {k:v-before.get(k,0) for k,v in rt.dispatch_stats().items() if v-before.get(k,0)}


def qualify(program,config,accepted=None):
    """Probe independent model copies; preserve training parameters and RNG states."""
    cp=cuda.cp
    from .training_builder.loaders.loss import build_loss
    from .operator_optimization import CATALOG
    catalog=json.loads(CATALOG.read_text())
    evidence=dict(gpu_fp32=True,first_order=True,library_ready=False,symbols=[],probe_errors=[])
    try:
        lib=rt.load_library();evidence['library_ready']=True
        evidence['symbols']=[s for s in ('hy_gemm','hy_conv','hy_im2col','hy_conv_pack','hy_pool','hy_col2im','hy_relu_backward') if hasattr(lib,s)]
    except Exception as exc:
        evidence['probe_errors'].append(str(exc))
    nstate=np.random.get_state();pstate=random.getstate();cstate=cp.random.get_random_state()
    try:
        # Do not advance the live DataLoader. Include full and final batch shapes.
        ds=program.dataloaders.train.dataset;bs=config['dataloader']['train']['batch_size']
        sizes=sorted({min(bs,len(ds)),len(ds)%bs or min(bs,len(ds))})
        batches=[]
        for n in sizes:
            batch=[ds[i] for i in range(n)]
            batches.append((cp.asarray(np.array([b[0] for b in batch])),cp.asarray(np.array([b[1] for b in batch]))))
        # Initialize lazy parameters on a disposable copy.
        cp.random.set_random_state(cp.random.RandomState(123));np.random.seed(123)
        template=deepcopy(program.model)
        template(batches[-1][0])
        template.cleargrads()
        def probe(cfg):
            results=[];start=rt.dispatch_stats()
            for x,t in batches:
                cp.random.set_random_state(cp.random.RandomState(456));np.random.seed(456)
                model=deepcopy(template)
                loss=build_loss(config['loss'],model=model,num_classes=config['dataset'].get('num_classes'))
                with rt.backend(**cfg):
                    y=model(x);l=loss(y,t);model.cleargrads();l.backward()
                cp.cuda.get_current_stream().synchronize()
                flat={};model._flatten_params(flat)
                results.extend([cp.asnumpy(y.data),cp.asnumpy(l.data)])
                results.extend(cp.asnumpy(p.grad.data) for _,p in sorted(flat.items()) if p.grad is not None)
            return results,delta(start)
        before=accepted or rt.current_config();reference,basecounts=probe(before)
        for group in catalog['groups']:
            op=group['operator'];verified=[];observed=0
            for target,meta in group['implementations'].items():
                if set(meta['symbols'])-set(evidence['symbols']):continue
                cfg=dict(before);cfg[op]=target
                try:
                    arrays,counts=probe(cfg)
                    if len(arrays)!=len(reference):raise ValueError('gradient structure differs')
                    for actual,expected in zip(arrays,reference):
                        if not np.isfinite(actual).all():raise ValueError('nonfinite probe output')
                        np.testing.assert_allclose(actual,expected,rtol=2e-3,atol=2e-5)
                    hit=effective(op,target,counts)
                    if hit:observed=max(observed,1)
                    if hit:verified.append(target)
                except Exception as exc:
                    evidence['probe_errors'].append(f'{op}/{target}: {exc}')
            # Native success proves path existence. The baseline reference is its
            # default counterpart, so returning to default can be qualified too.
            default='original' if op=='relu_backward' else 'cupy'
            if observed and default not in verified:verified.append(default)
            evidence[op]=dict(observed_calls=observed,geometry_valid=bool(observed),verified_targets=verified)
        return evidence
    finally:
        np.random.set_state(nstate);random.setstate(pstate);cp.random.set_random_state(cstate)


class NumericGuard(Callback):
    def on_batch_end(self,step,logs=None):
        if not np.isfinite(logs['loss']):raise FloatingPointError('nonfinite training loss')
        for p in self.trainer.model.params():
            for a in (p.data,p.grad.data if p.grad is not None else None):
                if a is not None and not bool(cuda.cp.isfinite(a).all()):
                    raise FloatingPointError('nonfinite parameter/gradient')


class OperatorLoop:
    def __init__(self,program,trainer,run_id,options=None):
        self.program,self.trainer,self.run_id=program,trainer,run_id
        self.options=options or {};self.accepted=rt.current_config();self.active=dict(self.accepted)
        self.config=json.loads(program.outputs.recorder.config_path.read_text(encoding='utf8'))
        self.root=program.outputs.recorder.artifact_dir/'optimization';self.root.mkdir()
        self.memory=OperatorMemory(self.options.get('memory_path',program.outputs.recorder.run_dir.parent/'operator-memory.sqlite'))
        self.selector=OperatorSelector(self.memory,seed=self.options.get('seed',0))
        self.evaluator=StrategyEvaluator(self.memory,EvaluationPolicy(delta=self.options.get('delta',.02)))
        self.evidence=qualify(program,self.config)
        (self.root/'qualification.json').write_text(json.dumps(self.evidence,indent=2),encoding='utf8')
        props=cuda.cp.cuda.runtime.getDeviceProperties(cuda.cp.cuda.runtime.getDevice())
        name=props['name'];name=name.decode() if isinstance(name,bytes) else str(name)
        framework_root=Path(rt.__file__).resolve().parents[2]
        framework_version=digest({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in framework_root.glob('*.py')})
        self.context=dict(hardware=name,framework_version=framework_version,operator_version=digest([Path(rt.__file__).read_text(),rt.library_path().read_bytes().hex()]) if rt.library_path().exists() else 'no-library',
            model_structure=self.config['model'],input_spec=self.config['dataset'],batch_size=program.dataloaders.train.batch_size,
            precision='float32',optimizer=self.config['optimizer'],worker_count=1,current_config=self.accepted)
        self.pending=None;self.baseline=None;self.records=[];self.windows=[];self.unevaluated=[]
        self.memory_incomplete=False
        self.suspended=False
        self.warmed=False
        self.original_train=trainer.train_one_epoch;self.original_evaluate=trainer.evaluate
        trainer.train_one_epoch=self.train_epoch
        trainer.evaluate=self.evaluate
        guard=NumericGuard();guard.set_trainer(trainer);trainer.callbacks.append(guard)

    def evaluate(self,*args,**kwargs):
        with rt.backend(**self.accepted):return self.original_evaluate(*args,**kwargs)

    def window(self,epoch,elapsed,counts,complete=True,error=None):
        c=self.config
        return dict(window_id=f'epoch-{epoch}',run_id=self.run_id,context_key=context_key(self.context),
            start_epoch=epoch,end_epoch=epoch,complete=complete,synchronized=complete,warmup_excluded=True,
            configuration_stable=True,numerically_valid=error is None,target_effective=True,
            correctness_verified=True,phase='train',elapsed_s=elapsed,config=dict(self.active),execution_error=error,
            gpu_guard='disabled',workload=dict(samples=len(self.program.dataloaders.train.dataset),
                batches=self.program.dataloaders.train.max_iter,batch_size=self.program.dataloaders.train.batch_size,
                worker_count=1,data_signature=digest(c['dataset']),input_signature=digest(c['model']),
                training_config_signature=digest({k:v for k,v in c.items() if k!='runtime'}),
                timing_scope='data_load_to_optimizer_completed',validation_every=1))

    def train_epoch(self,loader,epoch=1):
        if not self.warmed:
            self.warmup(loader)
            self.warmed=True
        # Re-qualify using current trained weights before a trial; warmup runs
        # only on copies and is excluded from measured epoch time.
        if self.pending:
            self.evidence=qualify(self.program,self.config,self.accepted)
            self.warmup(loader)
            ch=self.pending['change']
            if ch['after'] not in self.evidence[ch['operator']]['verified_targets']:
                self.unevaluated.append(self.pending['strategy_id']);self.pending=None
                self.active=dict(self.accepted)
        start=rt.dispatch_stats()
        timer=CompletedTimer(lambda:cuda.cp.cuda.get_current_stream().synchronize())
        try:
            with rt.backend(**self.active),timer:
                result=self.original_train(loader,epoch)
        except (Exception,KeyboardInterrupt) as exc:
            if self.pending:
                trial=self.window(epoch,None,delta(start),False,str(exc) or type(exc).__name__)
                evaluation=self.evaluator.evaluate(self.pending['strategy_id'],self.baseline,trial)
                self.settle(evaluation,'aborted')
            raise
        w=self.window(epoch,timer.elapsed_s,delta(start));self.windows.append(w)
        if self.pending:
            w['gpu_guard']=self.guard_result()
            if w['gpu_guard']=='collapse':self.suspended=True
            ch=self.pending['change']
            w['target_effective']=effective(ch['operator'],ch['after'],delta(start))
            evaluation=self.evaluator.evaluate(self.pending['strategy_id'],self.baseline,w)
            keep=evaluation['payload']['decision']=='keep'
            if keep:self.accepted=dict(self.active)
            self.settle(evaluation,'kept' if keep else 'rolled_back')
            self.pending=None;self.active=dict(self.accepted);self.baseline=None
        elif epoch<self.program.plan.epochs and not self.memory_incomplete and not self.suspended:
            self.context['current_config']=dict(self.accepted)
            w['context_key']=context_key(self.context)
            try:
                proposal=self.selector.select(self.run_id,self.context,self.evidence)['payload']
            except Exception as exc:
                self.memory_incomplete=True
                self.records.append(dict(selection_error=str(exc)))
                proposal=dict(action='skip')
            if proposal['action']=='apply':
                self.pending=proposal;self.baseline=w
                self.active=dict(self.accepted);self.active[proposal['change']['operator']]=proposal['change']['after']
        self.save()
        return result

    def warmup(self,loader):
        # Initialize lazy live weights outside measured time, then warm optimizer
        # kernels exclusively on copied model/optimizer state.
        from hytorch.training import Trainer
        from .training_builder.loaders.loss import build_loss
        cp=cuda.cp;ns=np.random.get_state();ps=random.getstate();cs=cp.random.get_random_state()
        try:
            ds=loader.dataset;n=min(loader.batch_size,len(ds))
            rows=[ds[i] for i in range(n)]
            x=cp.asarray(np.array([r[0] for r in rows]));t=cp.asarray(np.array([r[1] for r in rows]))
            with rt.backend(**self.active):
                if any(p.data is None for p in self.program.model.params()):
                    with test_mode():self.program.model(x)
                model,opt=deepcopy((self.program.model,self.program.optimizer))
                loss=build_loss(self.config['loss'],model=model,num_classes=self.config['dataset'].get('num_classes'))
                probe=Trainer(model,opt,loss)
                probe.train_one_epoch([(x,t)])
                for p in model.params():
                    for a in (p.data,p.grad.data if p.grad is not None else None):
                        if a is not None:cp.isfinite(a).all()
                cp.cuda.get_current_stream().synchronize()
        finally:
            np.random.set_state(ns);random.setstate(ps);cp.random.set_random_state(cs)

    def guard_result(self):
        if not self.options.get('gpu_guard',True):return 'disabled'
        monitor=getattr(self.trainer,'monitor',None)
        if monitor is None:return 'missing'
        train=[w['payload'] for w in monitor.windows if w['payload']['window']['phase']=='train']
        if len(train)<2:return 'missing'
        base,trial=train[-2:]
        guard=UtilizationGuard()
        status='ok'
        for device in base['devices']:
            u=device.get('utilization_pct')
            if u is None or device['valid_samples']['utilization_pct']<2:return 'missing'
            if u<guard.minimum:
                continue  # guard precondition not met; timing comparison remains valid
            gpu=device['gpu_id'];m=monitor.monitors[gpu];win=trial['window']
            rows=[r for r in list(m.gpu_samples) if win['start_elapsed_s'] <= (r['monotonic_ns']-monitor.started)/1e9 < win['end_elapsed_s']
                  and (r['monotonic_ns']-monitor.started)/1e9+r.get('sample_collection_s',0)<=win['end_elapsed_s']]
            vals=[r.get('gpu_utilization_pct') for r in rows]
            if len(vals)<2:return 'missing'
            for i in range(0,len(vals)-1,2):
                pair=vals[i:i+2]
                valid=all(type(v) in (float,int) and np.isfinite(v) for v in pair)
                signal=guard.observe(gpu,u,sum(pair)/2 if valid else None,valid=valid)
                if signal=='collapse':return signal
                if signal=='missing':status='missing'
        return status

    def settle(self,evaluation,outcome):
        try:self.evaluator.settle(evaluation,outcome)
        except Exception as exc:
            self.memory_incomplete=True
            self.records.append(dict(evaluation=evaluation,outcome=outcome,memory_error=str(exc)))
        else:self.records.append(dict(evaluation=evaluation,outcome=outcome))

    def save(self):
        doc=dict(accepted_config=self.accepted,records=self.records,windows=self.windows,
                 unevaluated=self.unevaluated,memory_incomplete=self.memory_incomplete,exploration_suspended=self.suspended)
        (self.root/'experiments.json').write_text(json.dumps(doc,indent=2,allow_nan=False),encoding='utf8')

    def close(self):
        if self.pending and not any(r.get('evaluation',{}).get('payload',{}).get('selection_id')==self.pending['strategy_id'] for r in self.records):
            self.unevaluated.append(self.pending['strategy_id'])
        self.save()

    def report_records(self):
        return [dict(run_id=self.run_id,workload_key=r['evaluation']['payload']['baseline']['context_key'],
            epoch=r['evaluation']['payload']['trial']['end_epoch'],
            proposal=dict(action='apply',strategy_id=r['evaluation']['payload']['selection_id'],
                change=self.memory.selection(r['evaluation']['payload']['selection_id'])['change']),
            evaluation=r['evaluation']['payload'],outcome=r['outcome']) for r in self.records
            if r.get('outcome') in ('kept','rolled_back','rollback_failed')]

    def artifacts(self):
        return [dict(kind='optimization',path=str(p)) for p in self.root.iterdir() if p.is_file()]+[dict(kind='optimization_memory',path=str(self.memory.path))]

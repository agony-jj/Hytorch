"""Deterministic candidate selection; execution and evaluation belong to Runner."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sqlite3
import time
from uuid import uuid4

CATALOG = Path(__file__).parent / 'profiles/operator_candidates.v1.json'
CONTEXT_FIELDS = {'hardware','framework_version','operator_version','model_structure','input_spec',
                  'batch_size','precision','optimizer','worker_count','current_config'}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def context_key(context):
    if set(context) != CONTEXT_FIELDS or any(v is None or v == '' for v in context.values()):
        raise ValueError('complete workload context required')
    if type(context['batch_size']) is not int or context['batch_size'] <= 0 or type(context['worker_count']) is not int or context['worker_count'] <= 0:
        raise ValueError('positive batch_size and worker_count required')
    return hashlib.sha256(canonical(context).encode()).hexdigest()


def action_key(change):
    if set(change) != {'operator','before','after'} or any(not isinstance(v,str) or not v for v in change.values()) or change['before']==change['after']:
        raise ValueError('invalid single change')
    return canonical(change)


class OperatorMemory:
    """Separate SQLite store; transactions prevent duplicate feedback updates."""
    def __init__(self,path):
        self.path=Path(path)
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with self.connect() as db:
            db.executescript('''CREATE TABLE IF NOT EXISTS selections
                (id TEXT PRIMARY KEY, run TEXT, context TEXT, document TEXT);
                CREATE TABLE IF NOT EXISTS feedback (id TEXT PRIMARY KEY, document TEXT);
                CREATE TABLE IF NOT EXISTS valuations
                (context TEXT, action TEXT, q REAL, n INTEGER, updated REAL, PRIMARY KEY(context,action));
                CREATE TABLE IF NOT EXISTS disabled
                (run TEXT, context TEXT, action TEXT, PRIMARY KEY(run,context,action));''')

    @contextmanager
    def connect(self):
        db=sqlite3.connect(self.path,timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def values(self,key):
        with self.connect() as db:
            return {a:dict(q=q,n=n) for a,q,n in db.execute('SELECT action,q,n FROM valuations WHERE context=?',(key,))}

    def disabled(self,run,key):
        with self.connect() as db:
            return {a for (a,) in db.execute('SELECT action FROM disabled WHERE run=? AND context=?',(run,key))}

    def save_selection(self,record):
        with self.connect() as db:
            db.execute('INSERT INTO selections VALUES(?,?,?,?)',(record['selection_id'],record['run_id'],record['context_key'],canonical(record)))

    def selection(self,selection_id):
        with self.connect() as db:
            row=db.execute('SELECT document FROM selections WHERE id=?',(selection_id,)).fetchone()
        if row is None: raise ValueError('unknown selection')
        return json.loads(row[0])

    def record_feedback(self,selection_id,*,status,reward=None,alpha=.2,details=None):
        if status not in ('comparable','incomparable','failed'):
            raise ValueError('invalid feedback status')
        if not isinstance(alpha,(int,float)) or isinstance(alpha,bool) or not math.isfinite(alpha) or not 0<alpha<=1:
            raise ValueError('alpha must be in (0,1]')
        if status=='comparable':
            if isinstance(reward,bool) or not isinstance(reward,(int,float)) or not math.isfinite(reward):
                raise ValueError('finite reward required')
        elif reward is not None:
            raise ValueError('invalid trials must not fabricate rewards')
        doc=canonical(dict(status=status,reward=reward,alpha=alpha,details=details))
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            old=db.execute('SELECT document FROM feedback WHERE id=?',(selection_id,)).fetchone()
            if old:
                if old[0]!=doc: raise ValueError('conflicting duplicate feedback')
                return False
            row=db.execute('SELECT document FROM selections WHERE id=?',(selection_id,)).fetchone()
            if row is None: raise ValueError('unknown selection')
            selected=json.loads(row[0]); change=selected['change']
            if change is None: raise ValueError('cannot evaluate skipped selection')
            key=selected['context_key']; a=action_key(change)
            if status=='comparable':
                old=db.execute('SELECT q,n FROM valuations WHERE context=? AND action=?',(key,a)).fetchone() or (0.,0)
                q=old[0]+alpha*(reward-old[0])
                if not math.isfinite(q): raise ValueError('nonfinite Q update')
                db.execute('INSERT OR REPLACE INTO valuations VALUES(?,?,?,?,?)',(key,a,q,old[1]+1,time.time()))
            elif status=='failed':
                db.execute('INSERT OR IGNORE INTO disabled VALUES(?,?,?)',(selected['run_id'],key,a))
            db.execute('INSERT INTO feedback VALUES(?,?)',(selection_id,doc))
        return True


def filter_candidates(current,evidence,catalog=None):
    """Evidence comes from verified runtime probes, never inferred from model name."""
    catalog=catalog or json.loads(CATALOG.read_text(encoding='utf8'))
    actions,rejected=[],[]
    for group in catalog['groups']:
        op=group['operator']
        if current.get(op) not in group['implementations']:
            raise ValueError(f'invalid current implementation: {op}')
        ev=evidence.get(op,{})
        for target,meta in group['implementations'].items():
            if target==current[op]: continue
            change=dict(operator=op,before=current[op],after=target)
            reason=None
            if not ev.get('observed_calls',0)>0: reason='execution path not observed'
            elif not ev.get('geometry_valid',False): reason='geometry not validated'
            elif target not in ev.get('verified_targets',[]): reason='target correctness/effectiveness not verified'
            elif not evidence.get('gpu_fp32',False): reason='GPU FP32 required'
            elif meta['symbols'] and not evidence.get('library_ready',False): reason='CUDA library unavailable'
            elif set(meta['symbols'])-set(evidence.get('symbols',[])): reason='CUDA symbol missing'
            elif op=='relu_backward' and not evidence.get('first_order',False): reason='first-order backward required'
            if reason: rejected.append(dict(change=change,reason=reason))
            else: actions.append(change)
    return actions,rejected


class OperatorSelector:
    def __init__(self,memory,*,tau=.1,epsilon=.1,seed=None):
        if isinstance(tau,bool) or not math.isfinite(tau) or tau<=0 or isinstance(epsilon,bool) or not math.isfinite(epsilon) or not 0<=epsilon<=1:
            raise ValueError('invalid tau/epsilon')
        self.memory,self.tau,self.epsilon=memory,tau,epsilon
        self.rng=random.Random(seed)

    def select(self,run_id,context,evidence):
        if not isinstance(run_id,str) or not run_id.strip(): raise ValueError('run_id required')
        from hytorch.backends.cuda.runtime import current_config,backend
        if set(context.get('current_config',{})) - {'training_kernels'} != set(current_config()) - {'training_kernels'}:
            raise ValueError('complete current_config required')
        with backend(**context['current_config']):
            pass
        key=context_key(context)
        actions,rejected=filter_candidates(context['current_config'],evidence)
        disabled=self.memory.disabled(run_id,key)
        active=[]
        for a in actions:
            if action_key(a) in disabled: rejected.append(dict(change=a,reason='disabled in current run/context'))
            else: active.append(a)
        values=self.memory.values(key)
        qs=[values.get(action_key(a),{}).get('q',0.) for a in active]
        # Subtract before division to avoid overflow for very small tau.
        weights=[math.exp((q-max(qs))/self.tau) for q in qs]
        probs=[(1-self.epsilon)*w/sum(weights)+self.epsilon/len(active) for w in weights]
        selected=self.rng.choices(active,weights=probs,k=1)[0] if active else None
        sid=uuid4().hex
        record=dict(selection_id=sid,run_id=run_id,context_key=key,context=deepcopy(context),
            evidence=deepcopy(evidence),rejected=rejected,tau=self.tau,epsilon=self.epsilon,
            candidates=[dict(change=a,q=q,n=values.get(action_key(a),{}).get('n',0),probability=p)
                        for a,q,p in zip(active,qs,probs)],change=selected)
        self.memory.save_selection(record)
        payload=(dict(action='apply',strategy_id=sid,change=selected) if selected else
                 dict(action='skip',reason='No verified legal candidates'))
        return dict(status='succeeded',payload=payload,events=['selection_record:'+sid],error=None,mock=False)


@contextmanager
def configuration_change(current,change):
    """Temporary scope for one whole training phase, preserving all other keys."""
    from hytorch.backends.cuda.runtime import backend,current_config
    action_key(change)
    if set(current)-{'training_kernels'}!=set(current_config())-{'training_kernels'} or current.get(change['operator'])!=change['before']:
        raise ValueError('stale or incomplete configuration')
    trial=dict(current); trial[change['operator']]=change['after']
    with backend(**trial):
        yield trial

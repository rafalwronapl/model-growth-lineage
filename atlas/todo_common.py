"""Shared helpers for the todo_model items (docs/TESTY_MODEL_KOD_2026-11-09.md).
lowprio (BELOW_NORMAL, 2 threads), atomic json checkpoint, paper_L / v3 rows with ids, batched margins / captures,
direct (frozen final-RMSNorm denominator) projection for Qwen/Llama, smoke subsetting via env TODO_SMOKE=<n rows>.
Outputs: analysis/atlas/todo_model/<item>/ (smoke runs: analysis/atlas/todo_model/_smoke/<item>/)."""
import sys,os,json,time
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
SMOKE=int(os.environ.get('TODO_SMOKE','0') or 0)
BASE=ROOT/'analysis'/'atlas'/'todo_model'
def outdir(item):
    d=BASE/('_smoke' if SMOKE else '')/item if SMOKE else BASE/item;d.mkdir(parents=True,exist_ok=True);return d
def lowprio(threads=2):
    torch.set_num_threads(threads)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:print('nice failed',e,flush=True)
class Ckpt:
    """json checkpoint: c.data dict, c.save() atomic (tmp -> os.replace), c.done(key)."""
    def __init__(s,path,meta=None):
        s.path=Path(path)
        s.data=json.load(open(s.path,encoding='utf-8')) if s.path.exists() else dict(meta=meta or {},steps={})
        s.data.setdefault('steps',{})
        # 10.11 audyt: sha skryptu głównego przy każdym (wznowionym) uruchomieniu
        try:
            import sys,hashlib;src=Path(sys.modules['__main__'].__file__)
            s._sha=hashlib.sha256(src.read_bytes()).hexdigest()[:12]
        except Exception:s._sha=None
        # 10.11 audyt Codexa: wznowienie z innym kodem lub inną konfiguracją (meta) = błąd, nie ciche mieszanie.
        # Świadome obejście: env TODO_ALLOW_RESUME_MISMATCH=1 (zapisywane w meta).
        if s.data['steps'] and os.environ.get('TODO_ALLOW_RESUME_MISMATCH')!='1':
            runs=s.data.get('meta',{}).get('script_sha_runs',[])
            if runs and s._sha and runs[-1]!=s._sha:
                raise SystemExit(f'Ckpt {s.path}: wznowienie innym kodem ({runs[-1]} -> {s._sha}); nowy katalog/ID albo TODO_ALLOW_RESUME_MISMATCH=1')
            if meta is not None:
                old={k:v for k,v in s.data.get('meta',{}).items() if k not in ('script_sha_runs','allow_mismatch')}
                if old and json.dumps(old,sort_keys=True,default=str)!=json.dumps(meta,sort_keys=True,default=str):
                    raise SystemExit(f'Ckpt {s.path}: meta (konfiguracja/dane) różni się od zapisanej; nowy katalog/ID albo TODO_ALLOW_RESUME_MISMATCH=1')
        if os.environ.get('TODO_ALLOW_RESUME_MISMATCH')=='1':s.data.setdefault('meta',{})['allow_mismatch']=True
        if s._sha:s.data.setdefault('meta',{}).setdefault('script_sha_runs',[]).append(s._sha)
    def done(s,k):return k in s.data['steps']
    def put(s,k,v):s.data['steps'][k]=v;s.save()
    def save(s):
        tmp=s.path.with_suffix('.tmp');json.dump(s.data,open(tmp,'w',encoding='utf-8'),indent=1,default=float);os.replace(tmp,s.path)
def atlas(name,threads=2):
    lowprio(threads)
    from atlas.model import Atlas
    return Atlas(None if name in (None,'qwen3-0.6b','model') else name,threads=threads)
def smoke_cut(rows,n=None):
    n=n or SMOKE
    if not n:return rows
    step=max(1,len(rows)//n);return rows[::step][:n]
def with_ids(A,rows):
    out=[]
    for r in rows:
        p=A.token_id(r['pos']);q=A.token_id(r['neg'])
        if p is None or q is None or p==q:continue
        out.append(dict(r,pos_id=p,neg_id=q,ids=A.ids([r['text']])[0]))
    return out
def paper_rows(A,task):
    return with_ids(A,json.load(open(ROOT/'data'/'paper_L'/f'{task}.json',encoding='utf-8')))
def v3_rows(A,tasks,split=None,max_per_task=400):
    from atlas.tasks import build
    r=build(A,max_per_task=max_per_task,tasks=tasks,version=3)
    return [x for x in r if split is None or x['split']==split]
def _groups(rows,bs=16):
    for i in range(0,len(rows),bs):
        g=list(range(i,min(i+bs,len(rows))));by={}
        for j in g:by.setdefault(len(rows[j]['ids']),[]).append(j)
        yield from by.values()
def margins(A,rows,zero=None,bs=16):
    out=np.zeros(len(rows))
    for idx in _groups(rows,bs):
        m=A.margins([rows[j]['ids'] for j in idx],torch.tensor([rows[j]['pos_id'] for j in idx]),torch.tensor([rows[j]['neg_id'] for j in idx]),zero=zero)
        out[idx]=m.numpy()
    return out
def acts(A,rows,layer,bs=16):
    """(n_rows, N) activations (input of down_proj, last token) of one layer."""
    out=None
    for idx in _groups(rows,bs):
        a=A.capture([rows[j]['ids'] for j in idx])[layer]
        if out is None:out=torch.zeros(len(rows),a.shape[1])
        out[idx]=a
    return out.numpy()
def final_norm(A):
    m=A.model;base=getattr(m,'model',m)
    if hasattr(base,'language_model'):base=base.language_model
    return base.norm
def norm_gain(A):
    nrm=final_norm(A);g=nrm.weight.float()
    return g+1 if 'Gemma' in type(nrm).__name__ else g
def final_rms(A,rows,bs=16):
    """rms of the final residual (input of the final norm) at the last token; Qwen/Llama RMSNorm only."""
    nrm=final_norm(A);eps=float(getattr(nrm,'variance_epsilon',getattr(nrm,'eps',1e-6)));out=np.zeros(len(rows));buf={}
    h=nrm.register_forward_pre_hook(lambda mod,args:buf.__setitem__('x',args[0][:,-1].float()))
    try:
        for idx in _groups(rows,bs):
            A.margins([rows[j]['ids'] for j in idx],torch.tensor([rows[j]['pos_id'] for j in idx]),torch.tensor([rows[j]['neg_id'] for j in idx]))
            out[idx]=torch.sqrt(buf['x'].pow(2).mean(-1)+eps).numpy()
    finally:h.remove()
    return out
def direct_proj(A,rows,layer,neurons,rms=None):
    """(n_rows, len(neurons)) per-unit-activation direct write onto the row's margin: (g*w_down_n).(W_pos-W_neg)/rms.
    Exact frozen-denominator direct term for Qwen/Llama (no post-MLP norm). Not valid for Gemma (post_feedforward_layernorm)."""
    assert 'gemma' not in A.name.lower(),'direct_proj invalid for gemma (post-FFN norm)'
    rms=final_rms(A,rows) if rms is None else rms;g=norm_gain(A);Wd=A.downs[layer].weight.float()[:,neurons]   # (d,k)
    dw=torch.stack([A.W[r['pos_id']].float()-A.W[r['neg_id']].float() for r in rows])                            # (n,d)
    return ((dw*g)@Wd).numpy()/rms[:,None]
def bh(ps,q=0.05):
    ps=np.asarray(ps,float);n=len(ps);o=np.argsort(ps);thr=q*np.arange(1,n+1)/n;ok=ps[o]<=thr
    k=np.max(np.where(ok)[0])+1 if ok.any() else 0;res=np.zeros(n,bool);res[o[:k]]=True;return res
def sign_p(x):
    """two-sided sign test p over non-zero entries."""
    from scipy.stats import binomtest
    x=np.asarray(x);x=x[x!=0]
    return 1.0 if len(x)==0 else float(binomtest(int((x>0).sum()),len(x)).pvalue)
def block_means(d,rows,key='block'):
    b={}
    for v,r in zip(d,rows):b.setdefault(r[key],[]).append(v)
    return {k:float(np.mean(v)) for k,v in b.items()}
def log(item,*a):
    s=time.strftime('%H:%M:%S ')+' '.join(map(str,a));print(s,flush=True)
    with open(outdir(item)/'log.txt','a',encoding='utf-8') as f:f.write(s+'\n')

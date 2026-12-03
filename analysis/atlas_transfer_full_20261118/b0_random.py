"""B0 (no model run): re-score existing TEST-row ablations of random control neurons ('rand|') with the frozen atlas rule
(atlas/stream_atlas.py l.196-201). Rows/classes rebuilt with the child tokenizer only (no forwards), digest checked against prediction.json.
Primary ctrl_max = child *_atlasI.json ctrl_max for the task (as in the child atlas). Sensitivity: ctrl_max = max |mean eff| of the
other rand neurons of the same task (leave-one-out), and of the same task|layer cell. No 'cp|' variants exist in these checkpoints;
'pred|', 'sec|', 'match|', 'pos|' are reported for comparison."""
import sys,json,importlib
from pathlib import Path
import numpy as np
from scipy.stats import beta
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer
from atlas.stream_redundancy import Shim
def confirmed(dd,cls,cm):
    dd=np.asarray(dd);eff=float(dd.mean());agree=float(np.mean(np.sign(dd)==np.sign(eff)));by={}
    for c,v in zip(cls,dd):by.setdefault(c,[]).append(v)
    return bool((abs(eff)>=0.25 and abs(eff)>=10*cm and agree>=0.8) or max(abs(np.mean(v)) for v in by.values())>=max(0.25,10*cm))
def cp(k,n):
    lo=0.0 if k==0 else beta.ppf(0.025,k,n-k+1);hi=1.0 if k==n else beta.ppf(0.975,k+1,n-k);return [k,n,k/n if n else None,float(lo),float(hi)]
PAIRS={'I':('atlas.heavy_I_common','Qwen2.5-32B'),'I_qwen3':('atlas.heavy_I3_common','Qwen3-32B')}
out={}
for d,(mod,child) in PAIRS.items():
    IC=importlib.import_module(mod);D=ROOT/'analysis/atlas/heavy_1110'/d
    P=json.load(open(D/'prediction.json'));fit,test,_=IC.rows(Shim(AutoTokenizer.from_pretrained(ROOT/'models'/child)))
    assert IC.rows_digest(fit,test)==P['rows']['digest'],'row digest mismatch'
    A=json.load(open(D/f'{child}_atlasI.json'))['results'];CM={v['task']:v['ctrl_max'] for v in A.values()}
    M=json.load(open(D/'test_ckpt.json'))['steps']['ablation']['margins']
    R={tuple(k.split('||')):{int(i):v for i,v in m.items()} for k,m in M.items()}
    tasks=sorted({t for t,_ in R});res={}
    for t in tasks:
        b=R[(t,'base')];ix=sorted(b);cls=[test[i]['cls'] for i in ix]
        assert all(test[i]['task']==t for i in ix)
        for (tt,lab),m in R.items():
            if tt!=t or lab=='base':continue
            dd=np.array([m[i]-b[i] for i in ix]);res[(t,lab)]=dict(dd=dd,cls=cls,mean=float(dd.mean()))
    rows=[]
    for (t,lab),r in res.items():
        kind=lab.split('|')[0];layer=None
        if kind=='rand':layer=int(lab.split('|')[1].split('N')[0][1:])
        others=[abs(x['mean']) for (t2,l2),x in res.items() if t2==t and l2.startswith('rand|') and l2!=lab]
        cell=[abs(x['mean']) for (t2,l2),x in res.items() if t2==t and l2.startswith(f'rand|L{layer}N') and l2!=lab] if layer is not None else others
        rows.append(dict(task=t,label=lab,kind=kind,layer=layer,eff=r['mean'],
            conf_atlas=confirmed(r['dd'],r['cls'],CM[t]),conf_loo_task=confirmed(r['dd'],r['cls'],max(others,default=0)),
            conf_loo_cell=confirmed(r['dd'],r['cls'],max(cell,default=0)),conf_cm0=confirmed(r['dd'],r['cls'],0.0)))
    def agg(sel,key):
        s=[r for r in rows if sel(r)];return cp(sum(r[key] for r in s),len(s))
    keys=['conf_atlas','conf_loo_task','conf_loo_cell','conf_cm0']
    o=dict(child=child,ctrl_max_atlas=CM,overall={k:agg(lambda r:r['kind']=='rand',k) for k in keys},
        per_task={t:{k:agg(lambda r,t=t:r['kind']=='rand' and r['task']==t,k) for k in keys} for t in tasks},
        per_layer={str(L):{k:agg(lambda r,L=L:r['kind']=='rand' and r['layer']==L,k) for k in keys} for L in sorted({r['layer'] for r in rows if r['layer'] is not None})},
        compare={kd:{k:agg(lambda r,kd=kd:r['kind']==kd,k) for k in keys} for kd in sorted({r['kind'] for r in rows}-{'rand'})},
        rand_confirmed=[dict(task=r['task'],label=r['label'],eff=r['eff']) for r in rows if r['kind']=='rand' and r['conf_atlas']],
        max_abs_rand_eff=max(abs(r['eff']) for r in rows if r['kind']=='rand'),cp_variants=0)
    out[d]=o
json.dump(dict(note=__doc__,format='[k,n,rate,ci_lo,ci_hi] Clopper-Pearson 95%',pairs=out),open(Path(__file__).with_name('b0_random.json'),'w'),indent=1)
print(json.dumps({d:dict(overall=o['overall'],compare=o['compare'],maxeff=o['max_abs_rand_eff']) for d,o in out.items()},indent=0))

import json,math,sys,numpy as np
sys.path.insert(0,'C:/Users/rafal/interpretability-lab')
from atlas.heavy_common import ROOT
from atlas import heavy_I_common as IC, decomp_pron as DP
from atlas.stream_redundancy import Shim
from atlas.heavy_twin_vs_old_v2 import fisher_greater
from transformers import AutoTokenizer
sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/'Qwen2.5-32B'));fit,test,_=IC.rows(sh)
P=json.load(open(ROOT/'analysis/atlas/heavy_1110/I/prediction.json'));assert IC.rows_digest(fit,test)==P['rows']['digest']
Mr=json.load(open(ROOT/'analysis/atlas/heavy_1110/I/test_ckpt.json'))['steps']['ablation']['margins']
I=json.load(open(ROOT/'analysis/atlas/heavy_1110/I/result.json'))['primary']
out=[];fake=[];real=[]
for p in I:
    t=p['task'];idx=[i for i,r in enumerate(test) if r['task']==t and (not p['eval_cls'] or r['cls']==p['eval_cls'])]
    blk=np.array([test[i]['block'] for i in idx]);b=Mr[f'{t}||base']
    d=lambda lab:np.array([Mr[f'{t}||{lab}'][str(i)]-b[str(i)] for i in idx])
    if len(set(blk))<5:continue
    do=d('pred|'+p['child']);tw=f"L{p['cl']}N{p['cn']+13824}";dt=d(f'sec|{tw}|twin');s=p['sign'];D=s*(dt-do);ci=DP.boot_ci(D,blk)
    cmp='TWIN>OLD' if ci[0]>0 else 'OLD>TWIN' if ci[1]<0 else 'TIE'
    mk=[k.split('||')[1] for k in Mr if k.startswith(t+'||match|') and k.split('|')[-1].startswith(f"L{p['cl']}N")]
    th=float(np.percentile([abs(d(x).mean()) for x in mk],95))
    cit=DP.boot_ci(dt,blk);c2=bool((cit[0]>0 or cit[1]<0) and abs(dt.mean())>th);real.append(c2)
    rk=[k.split('||')[1] for k in Mr if k.startswith(t+'||rand|') and k.endswith('') and k.split('|')[-1].startswith(f"L{p['cl']}N")]
    for lab in rk:
        x=d(lab);cr=DP.boot_ci(x,blk);fake.append(bool((cr[0]>0 or cr[1]<0) and abs(x.mean())>th))
    out.append(dict(cell=f"{t}|{p['child']}",cmp=cmp,d_twin=round(float(dt.mean()),4),thr_proxy=round(th,4),ratio=round(abs(dt.mean())/th,2),carries2=c2,twin_carries=bool(c2 and s*dt.mean()>0)))
for o in out:print(o)
n=len(real);a=sum(real);f=sum(fake);nf=len(fake);rate=f/nf
print('n_eval',n,'real carries2',a,'fake',f,'/',nf,'rate',round(rate,3))
nto=sum(o['cmp']=='TWIN>OLD' and o['twin_carries'] for o in out);print('nto proxy',nto)
# fisher with 20 null draws (NRP=2): p for expected and extreme fake counts
for fb in range(0,6):print('fake',fb,'/20 ->',round(fisher_greater(a,n,fb,20),4))

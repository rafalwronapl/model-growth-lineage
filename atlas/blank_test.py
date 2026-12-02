"""Blank-gap neuron ('____' writer) across local models: full causal profile, same standard as Qwen3-0.6B C6.

Per model: take the top-2 'writes' blank neurons from analysis/atlas/<model>/weight_search.json (runs the
weight search if missing). Fact prompts (block = entity): capitals, official languages, plus the same capital
prompts in a worksheet frame ('Fill in the blank: ...') to test the worksheet-data hypothesis.
For each neuron and frame:
 - zero-ablation: change of log p(first token of the correct answer), per-block mean, bootstrap CI (2000),
   sign-flip p (10000), 30 random same-layer controls (p99 of |effect|);
 - blank mass (all underscore-only tokens) before/after; top-1 accuracy before/after;
 - activation of the neuron (last token) and its Spearman correlation with baseline entropy and with
   baseline p(correct) (does it fire when the model is unsure?).
Output: analysis/atlas/blank_crossmodel/<model>.json and SUMMARY.md
Usage: python -m atlas.blank_test <model> [<model> ...]   (model 'qwen3-0.6b' = default loader)
"""
import sys,json,subprocess
from pathlib import Path
import numpy as np,torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas.model import Atlas
OUT=ROOT/'analysis'/'atlas'/'blank_crossmodel';OUT.mkdir(parents=True,exist_ok=True)
CAP=[('France','Paris'),('Germany','Berlin'),('Italy','Rome'),('Spain','Madrid'),('Japan','Tokyo'),('Egypt','Cairo'),('Russia','Moscow'),('Greece','Athens'),('Poland','Warsaw'),('Austria','Vienna'),('Cuba','Havana'),('Kenya','Nairobi'),('Thailand','Bangkok'),('Chile','Santiago'),('Iran','Tehran'),('Nepal','Kathmandu'),('Qatar','Doha'),('Lebanon','Beirut'),('Peru','Lima'),('Norway','Oslo'),('Sweden','Stockholm'),('Portugal','Lisbon'),('Ireland','Dublin'),('Hungary','Budapest')]
LANG=[('France','French'),('Germany','German'),('Italy','Italian'),('Spain','Spanish'),('Japan','Japanese'),('Russia','Russian'),('Greece','Greek'),('Poland','Polish'),('Portugal','Portuguese'),('Brazil','Portuguese'),('Mexico','Spanish'),('China','Chinese'),('Turkey','Turkish'),('Sweden','Swedish'),('Norway','Norwegian'),('Hungary','Hungarian')]
FRAMES={'capital':(CAP,'The capital of {} is'),'language':(LANG,'The official language of {} is'),
        'capital_worksheet':(CAP,'Fill in the blank: The capital of {} is'),
        'capital_qa':(CAP,'Q: What is the capital of {}?\nA:'),
        'capital_encyclopedic':(CAP,'{} is a country with a long history. Its capital city is')}
def spearman(a,b):
    ra=np.argsort(np.argsort(a));rb=np.argsort(np.argsort(b));return float(np.corrcoef(ra,rb)[0,1])
def run(model):
    name=None if model=='qwen3-0.6b' else model
    ws=ROOT/'analysis'/'atlas'/model/'weight_search.json'
    if not ws.exists():subprocess.run([sys.executable,'-m','atlas.weight_search',model],cwd=ROOT,check=True)
    cand=[x for x in json.load(open(ws))['concepts']['blank'] if x['direction']=='writes'][:2]
    A=Atlas(name,threads=4);rng=np.random.default_rng(1105)
    under=[i for tk,i in A.tok.get_vocab().items() if set(A.tok.convert_tokens_to_string([tk]).strip())=={'_'}]
    R=dict(model=model,neurons={},n_under=len(under))
    for c in cand:
        l,n=map(int,c['neuron'][1:].split('N'));res=dict(z=c['z'],depth=c['depth'])
        for fr,(pairs,tpl) in FRAMES.items():
            items=[(e,tpl.format(e),A.token_id(' '+a) or A.tok(' '+a,add_special_tokens=False)['input_ids'][0]) for e,a in pairs]
            xs=A.ids([x[1] for x in items]);by={}
            for i,x in enumerate(xs):by.setdefault(len(x),[]).append(i)
            def effect(k,base=None):
                d=np.zeros(len(items));bm=np.zeros(len(items));am=np.zeros(len(items));acc0=np.zeros(len(items));acc1=np.zeros(len(items));ent=np.zeros(len(items));p0=np.zeros(len(items))
                for g in by.values():
                    q=[xs[i] for i in g];b0=A.last_logprobs(q);b1=A.last_logprobs(q,zero={l:[k]})
                    for j,i in enumerate(g):
                        t=items[i][2];d[i]=float(b1[j,t]-b0[j,t]);bm[i]=float(b0[j,under].exp().sum());am[i]=float(b1[j,under].exp().sum())
                        acc0[i]=float(b0[j].argmax()==t);acc1[i]=float(b1[j].argmax()==t);ent[i]=float(-(b0[j].exp()*b0[j]).sum());p0[i]=float(b0[j,t].exp())
                return d,bm,am,acc0,acc1,ent,p0
            d,bm,am,acc0,acc1,ent,p0=effect(n)
            acts=np.zeros(len(items))
            for g in by.values():
                a=A.capture([xs[i] for i in g])[l,:,n].numpy()
                for j,i in enumerate(g):acts[i]=a[j]
            boots=[rng.choice(d,len(d)).mean() for _ in range(2000)]
            flips=np.array([(d*rng.choice([-1,1],len(d))).mean() for _ in range(10000)])
            ctrl=[k for k in rng.choice(A.N,31,replace=False) if k!=n][:30]
            rand=[abs(effect(int(k))[0].mean()) for k in ctrl]
            res[fr]=dict(blocks=len(d),dlogp_correct=float(d.mean()),ci95=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))],
                p_perm=float((np.sum(np.abs(flips)>=abs(d.mean()))+1)/10001),random_p99=float(np.percentile(rand,99)),
                blank_mass_before=float(bm.mean()),blank_mass_after=float(am.mean()),acc_before=float(acc0.mean()),acc_after=float(acc1.mean()),
                dlogp_renorm_only=float(np.mean(np.log(np.clip(1-am,1e-9,1)/np.clip(1-bm,1e-9,1)))),effect_minus_renorm=float(d.mean()-np.mean(np.log(np.clip(1-am,1e-9,1)/np.clip(1-bm,1e-9,1)))),act_mean=float(acts.mean()),rho_act_entropy=spearman(acts,ent),rho_act_pcorrect=spearman(acts,p0))
            r=res[fr];r['passes']=bool(r['ci95'][0]*r['ci95'][1]>0 and abs(r['dlogp_correct'])>r['random_p99'] and r['p_perm']<0.05)
            print(model,c['neuron'],fr,{k:(round(v,3) if isinstance(v,float) else v) for k,v in r.items() if k!='ci95'},flush=True)
            R['neurons'][c['neuron']]=res;json.dump(R,open(OUT/f'{model}.json','w'),indent=1)
    del A
def summary():
    L=['# Blank-gap neuron across models','','| model | neuron | z | frame | Δlogp correct | CI95 | ctrl p99 | blank mass before→after | acc before→after | renorm-only | ρ(act,entropy) | passes |','|---|---|---|---|---|---|---|---|---|---|---|---|']
    for f in sorted(OUT.glob('*.json')):
        R=json.load(open(f))
        for nm,res in R['neurons'].items():
            for fr in FRAMES:
                if fr in res:
                    r=res[fr];L.append(f"| {R['model']} | {nm} | {res['z']} | {fr} | {r['dlogp_correct']:+.3f} | [{r['ci95'][0]:+.2f},{r['ci95'][1]:+.2f}] | {r['random_p99']:.3f} | {r['blank_mass_before']:.3f}→{r['blank_mass_after']:.3f} | {r['acc_before']:.2f}→{r['acc_after']:.2f} | {r['dlogp_renorm_only']:+.3f} | {r['rho_act_entropy']:+.2f} | {r['passes']} |")
    (OUT/'SUMMARY.md').write_text('\n'.join(L),encoding='utf-8')
if __name__=='__main__':
    for m in sys.argv[1:]:
        try:run(m)
        except Exception as e:print('FAIL',m,repr(e),flush=True)
        summary()

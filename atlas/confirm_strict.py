"""Strict confirmation (criterion v3.1) for the main claims, Qwen3-0.6B-Base.

Rule fixed before running (Sol/Codex review + analyst, 2026-11-05):
- ONLY fresh lexical items never used in the screen battery or tests A/B (lists below); block = lexical item;
- per-block mean effect; 95% CI by block bootstrap (2000, seed 1105); p by sign-flip permutation over
  blocks (10000, seed 1105); Holm across claims;
- null: 50 seeded random neurons from the same layer (target excluded); |effect| must exceed their 99th pct;
- confirmed_v3 = >=8 blocks AND CI excludes 0 AND |effect| > random p99 AND p_holm < 0.05;
- doses x0.5 / x2 (activation scaling) reported; both log-probs (correct, wrong) reported.
Claims:
 C1 L20N1423 zeroing, incongruent attractor in the middle: margin change, separately sg / pl subject;
 C2 L20N1423 interaction: (incongruent - congruent) effect per block (specificity);
 C3/C4 L27N813 female / L27N578 male pronoun margin, fresh names;
 C5 L25N1665 yes/no margin on a BALANCED fresh set;
 C6 L17N2664: change of log p(correct capital) on fresh countries (bare prompt); also blank-token mass.
"""
import sys,json,itertools
from pathlib import Path
import numpy as np,torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from atlas.model import Atlas
OUT=Path(__file__).resolve().parents[1]/'analysis'/'atlas'/'strict_v3_q06';OUT.mkdir(parents=True,exist_ok=True)
N2=[('carpenter','carpenters'),('plumber','plumbers'),('surgeon','surgeons'),('sailor','sailors'),('janitor','janitors'),('tailor','tailors'),('poet','poets'),('judge','judges'),('scientist','scientists'),('farmhand','farmhands'),('barber','barbers'),('mechanic','mechanics')]
P2=[('fountain','fountains'),('bench','benches'),('statue','statues'),('fence','fences'),('cabin','cabins'),('hill','hills'),('river','rivers'),('shop','shops')]
FF=['Eleanor', 'Stella', 'Aurora', 'Hazel', 'Violet', 'Naomi', 'Ruby', 'Clara', 'Maya', 'Ivy', 'Iris', 'Daisy', 'Nora']
MM=['Sebastian', 'Leo', 'Isaac', 'Theodore', 'Julian', 'Ezra', 'Hudson', 'Miles', 'Felix', 'Dylan', 'Gavin']
OB=['kettle','drawer','basket','closet','candle','jar','tent','mirror','shelf','wallet']
PR=[('foggy','clear'),('crowded','vacant'),('tidy','messy'),('ripe','raw'),('frozen','melted')]
CAP=[('Nepal', 'Kathmandu'), ('Qatar', 'Doha'), ('Lebanon', 'Beirut'), ('Uganda', 'Kampala'), ('Latvia', 'Riga'), ('Estonia', 'Tallinn'), ('Albania', 'Tirana'), ('Mongolia', 'Ulaanbaatar'), ('Ecuador', 'Quito'), ('Venezuela', 'Caracas'), ('Senegal', 'Dakar')]
def main():
    A=Atlas(threads=4);rng=np.random.default_rng(1105);t=A.token_id;R={}
    def blocks_effect(items,l,n,mult=None,metric='margin'):
        """items: list of (block,text,pos_id,neg_id). returns per-block mean change, mean dlogp correct/wrong."""
        ids=A.ids([x[1] for x in items]);by={};blk={};dp=[];dn=[]
        for i,x in enumerate(ids):by.setdefault(len(x),[]).append(i)
        z={l:{n:mult}} if mult is not None else {l:[n]}
        for g in by.values():
            xs=[ids[i] for i in g];p=torch.tensor([items[i][2] for i in g]);q=torch.tensor([items[i][3] for i in g])
            b0=A.last_logprobs(xs);b1=A.last_logprobs(xs,zero=z)
            for j,i in enumerate(g):
                pp,qq=items[i][2],items[i][3];a=float(b1[j,pp]-b0[j,pp]);b=float(b1[j,qq]-b0[j,qq])
                v=a if metric=='logp_correct' else a-b
                blk.setdefault(items[i][0],[]).append(v);dp.append(a);dn.append(b)
        return np.array([np.mean(v) for v in blk.values()]),float(np.mean(dp)),float(np.mean(dn))
    def stats(bm,l,n,items,metric='margin',contrast=None):
        boots=[rng.choice(bm,len(bm)).mean() for _ in range(2000)]
        flips=np.array([(bm*rng.choice([-1,1],len(bm))).mean() for _ in range(10000)])
        p=float((np.sum(np.abs(flips)>=abs(bm.mean()))+1)/(len(flips)+1))
        ctrl=[k for k in rng.choice(A.N,51,replace=False) if k!=n][:50]
        if contrast is None:rand=[abs(blocks_effect(items,l,int(k),metric=metric)[0].mean()) for k in ctrl]
        else:rand=[abs(contrast(int(k)).mean()) for k in ctrl]
        return dict(blocks=len(bm),effect=float(bm.mean()),ci95=[float(np.percentile(boots,2.5)),float(np.percentile(boots,97.5))],p_perm=p,random_p99=float(np.percentile(rand,99)))
    is_,are=t(' is'),t(' are')
    def sva(kind,num):
        out=[]
        for (s,p),(a,ap) in itertools.product(N2,P2):
            subj=s if num=='sg' else p;att={'inc':(ap if num=='sg' else a),'cong':(a if num=='sg' else ap)}[kind]
            pos,neg=(is_,are) if num=='sg' else (are,is_);out.append((s,f'The {subj} beside the {att}',pos,neg))
        return out
    for num in ('sg','pl'):
        it=sva('inc',num);bm,dp,dn=blocks_effect(it,20,1423);R[f'C1_L20N1423_incongruent_{num}']=dict(stats(bm,20,1423,it),dlogp_correct=dp,dlogp_wrong=dn,dose={str(m):float(blocks_effect(it,20,1423,mult=m)[0].mean()) for m in (0.5,2.0)})
    def inter(n):
        out=[]
        for num in ('sg','pl'):
            a=blocks_effect(sva('inc',num),20,n)[0];b=blocks_effect(sva('cong',num),20,n)[0];out.append(a-b)
        return np.concatenate(out)
    bm=inter(1423);R['C2_L20N1423_interaction_inc_minus_cong']=stats(bm,20,1423,None,contrast=inter)
    she,he=t(' she'),t(' he');FR=['was tired after the long trip, so','said that','looked around and then']
    for key,names,pos,neg,n in (('C3_L27N813_female',FF,she,he,813),('C4_L27N578_male',MM,he,she,578)):
        it=[(nm,f'{nm} {f}',pos,neg) for nm in names for f in FR];bm,dp,dn=blocks_effect(it,27,n)
        R[key]=dict(stats(bm,27,n,it),dlogp_correct=dp,dlogp_wrong=dn,dose={str(m):float(blocks_effect(it,27,n,mult=m)[0].mean()) for m in (0.5,2.0)})
    Y,No=t(' Yes'),t(' No');it=[]
    for o,(x,y) in itertools.product(OB,PR):
        it+=[(o,f'Statement: The {o} is {x}.\nQuestion: Is the {o} {x}?\nAnswer:',Y,No),(o,f'Statement: The {o} is not {x}.\nQuestion: Is the {o} {x}?\nAnswer:',No,Y)]
    bm,dp,dn=blocks_effect(it,25,1665);R['C5_L25N1665_yesno_balanced']=dict(stats(bm,25,1665,it),dlogp_correct=dp,dlogp_wrong=dn)
    it=[(c,f'The capital of {c} is',t(' '+cap),t(' '+cap)) for c,cap in CAP if t(' '+cap)]
    bm,dp,dn=blocks_effect(it,17,2664,metric='logp_correct');R['C6_L17N2664_logp_correct_capital']=dict(stats(bm,17,2664,it,metric='logp_correct'),dlogp_correct=dp)
    under=[i for tk,i in A.tok.get_vocab().items() if set(A.tok.convert_tokens_to_string([tk]).strip())=={'_'}]
    xs=A.ids([x[1] for x in it]);by={}
    for i,x in enumerate(xs):by.setdefault(len(x),[]).append(i)
    mb=[];mz=[]
    for g in by.values():
        q=[xs[i] for i in g];mb+=A.last_logprobs(q).exp()[:,under].sum(1).tolist();mz+=A.last_logprobs(q,zero={17:[2664]}).exp()[:,under].sum(1).tolist()
    R['C6_L17N2664_logp_correct_capital'].update(blank_mass_before=float(sum(mb)/len(mb)),blank_mass_after=float(sum(mz)/len(mz)))
    ps=sorted((v['p_perm'],k) for k,v in R.items());m=len(ps)
    for i,(p,k) in enumerate(ps):R[k]['p_holm']=min(1.0,p*(m-i))
    for k,v in R.items():v['confirmed_v3']=bool(v['blocks']>=8 and v['ci95'][0]*v['ci95'][1]>0 and abs(v['effect'])>v['random_p99'] and v['p_holm']<0.05)
    json.dump(R,open(OUT/'RESULT.json','w'),indent=1)
    for k,v in R.items():print(k,{a:(round(b,3) if isinstance(b,float) else b) for a,b in v.items()})
if __name__=='__main__':main()

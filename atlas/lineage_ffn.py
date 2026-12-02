"""FFN widening recipe for a depth+width upscaled pair (default Qwen2.5-14B -> Qwen2.5-32B).

For chosen (A layer, B layer) pairs from the lineage map, fetch full gate/up/down of both layers and ask:
 1) old block: cos(gate_A[i], gate_B[i]) for i < ff_A (same for up rows and down columns);
 2) new block (i >= ff_A): best-matching A neuron by gate cosine -> distribution of max cos
    (copy/permutation -> high; random init -> ~ null max); null = max cos of a random gaussian row;
 3) triplet consistency: for new neurons whose best gate match k has cos>0.3, is up/down also matched to k?
 4) scale: norm ratios new/old rows (halved down columns would indicate function-preserving split);
 5) embeddings: cos of embed_tokens rows A vs B for 4096 tokens (d is shared).
Output: analysis/atlas/lineage/ffn_<A>__<B>.json
Usage: python -m atlas.lineage_ffn [A] [B] [pairs like 10:10,24:40,44:60] [n_new=2048]
"""
import sys,json
from pathlib import Path
import numpy as np,torch
from atlas.lineage import index
from atlas.remote_weight_search import fetch
F=torch.nn.functional
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage'
def T(loc,suffix,rows=None):
    nm=[n for n in loc if n.endswith(suffix)][0];return fetch(*loc[nm],rows=rows)
def main(a='Qwen/Qwen2.5-14B',b='Qwen/Qwen2.5-32B',pairs='10:10,24:40,44:60',n_new='2048'):
    n_new=int(n_new);LA,LB=index(a),index(b);res=dict(A=a,B=b,layers=[]);g=torch.Generator().manual_seed(0)
    for p in pairs.split(','):
        la,lb=map(int,p.split(':'));r=dict(la=la,lb=lb)
        gA=T(LA,f'layers.{la}.mlp.gate_proj.weight');uA=T(LA,f'layers.{la}.mlp.up_proj.weight');dA=T(LA,f'layers.{la}.mlp.down_proj.weight').T.contiguous()
        gB=T(LB,f'layers.{lb}.mlp.gate_proj.weight');uB=T(LB,f'layers.{lb}.mlp.up_proj.weight');dB=T(LB,f'layers.{lb}.mlp.down_proj.weight').T.contiguous()
        fa,fb=gA.shape[0],gB.shape[0];r['ff']=[fa,fb]
        for nm,X,Y in (('gate',gA,gB),('up',uA,uB),('down',dA,dB)):
            c=(F.normalize(X,dim=1)*F.normalize(Y[:fa],dim=1)).sum(1);r[f'old_{nm}_cos_mean']=float(c.mean());r[f'old_{nm}_cos_p10']=float(c.quantile(0.1))
            r[f'old_{nm}_norm_ratio']=float((Y[:fa].norm(dim=1)/X.norm(dim=1).clamp_min(1e-8)).median())
        sel=torch.randperm(fb-fa,generator=g)[:n_new]+fa
        An=F.normalize(gA,dim=1);best=[];bk=[]
        for s in range(0,len(sel),512):
            S=F.normalize(gB[sel[s:s+512]],dim=1)@An.T;v,k=S.max(1);best.append(v);bk.append(k)
        best=torch.cat(best);bk=torch.cat(bk)
        rnd=F.normalize(torch.randn(512,gA.shape[1],generator=g),dim=1)@An.T;null=rnd.max(1).values
        r['new_gate_bestcos_quantiles']={q:float(best.quantile(q)) for q in (0.1,0.5,0.9,0.99)}
        r['null_bestcos_quantiles']={q:float(null.quantile(q)) for q in (0.5,0.99)}
        r['new_frac_above_null99']=float((best>null.quantile(0.99)).float().mean())
        m=best>0.3;r['new_matched_frac_cos>0.3']=float(m.float().mean())
        if m.any():
            j=sel[m];k=bk[m]
            r['matched_up_cos_mean']=float((F.normalize(uB[j],dim=1)*F.normalize(uA[k],dim=1)).sum(1).mean())
            r['matched_down_cos_mean']=float((F.normalize(dB[j],dim=1)*F.normalize(dA[k],dim=1)).sum(1).mean())
            r['matched_unique_sources']=int(k.unique().numel())
        r['new_vs_old_norm_ratio_gate']=float(gB[fa:].norm(dim=1).median()/gB[:fa].norm(dim=1).median())
        r['new_vs_old_norm_ratio_down']=float(dB[fa:].norm(dim=1).median()/dB[:fa].norm(dim=1).median())
        print(r,flush=True);res['layers'].append(r);del gA,uA,dA,gB,uB,dB
    eA=T(LA,'embed_tokens.weight',rows=(0,4096));eB=T(LB,'embed_tokens.weight',rows=(0,4096))
    c=(F.normalize(eA,dim=1)*F.normalize(eB,dim=1)).sum(1);res['embed_cos_mean']=float(c.mean());res['embed_cos_p10']=float(c.quantile(0.1))
    print('embed',res['embed_cos_mean'],res['embed_cos_p10'],flush=True)
    json.dump(res,open(OUT/f"ffn_{a.replace('/','_')}__{b.replace('/','_')}.json",'w'),indent=1)
if __name__=='__main__':main(*sys.argv[1:])

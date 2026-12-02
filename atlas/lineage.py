"""Weight lineage test between two HF models (no full download, HTTP range requests).

Question: was model B built from model A (depth/width growth, continued pretraining)?
Signal: gate_proj rows are neurons (contiguous in safetensors) -> fetch the first R neurons of a layer.
Fused `gate_up_proj` (Phi-3) is supported: the gate half is rows [0, ff) (fix 2026-11-08).
For A layer la and B layer lb: diag = mean cosine of neuron i(A) vs neuron i(B) over i<R,
null = same with B rows randomly permuted (independent models give ~0 both ways).
Hidden dims are truncated to min(d_A,d_B) (reported). Scans every sampled A layer against ALL B layers,
so the best offset is found, not assumed.
Output: analysis/atlas/lineage/<A>__<B>.json
Usage: python -m atlas.lineage <repoA> <repoB> [R=256] [step=4]
"""
import sys,json
from pathlib import Path
import numpy as np,torch
from huggingface_hub import hf_hub_url,HfApi
from atlas.remote_weight_search import header,fetch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage';OUT.mkdir(parents=True,exist_ok=True)
def index(repo):
    loc={}
    for f in HfApi().list_repo_files(repo):
        if f.endswith('.safetensors'):
            url=hf_hub_url(repo,f);h,base=header(url)
            for n,s in h.items():
                if n!='__metadata__':loc[n]=(url,base,s)
    return loc
def gate_spec(loc,l):
    """(url,base,spec,ff) of the gate matrix of layer l. Handles separate `gate_proj` and fused `gate_up_proj`
    (Phi-3: rows [0,ff) = gate, rows [ff,2ff) = up, as in HF Phi3MLP `chunk(2, dim=-1)`). ff = number of neurons."""
    nm=[n for n in loc if n.endswith(f'layers.{l}.mlp.gate_proj.weight')]
    if nm:url,base,spec=loc[nm[0]];return url,base,spec,spec['shape'][0]
    nm=[n for n in loc if n.endswith(f'layers.{l}.mlp.gate_up_proj.weight')]
    if not nm:raise KeyError(f'layer {l}: no gate_proj / gate_up_proj in index')
    url,base,spec=loc[nm[0]];return url,base,spec,spec['shape'][0]//2
def gate(loc,l,R):
    url,base,spec,ff=gate_spec(loc,l)
    return fetch(url,base,spec,(0,min(R,ff))),[ff,spec['shape'][1]]
def gate_full(loc,l):
    """Whole gate matrix (ff, d) of layer l; for fused gate_up_proj only the gate half is fetched."""
    url,base,spec,ff=gate_spec(loc,l);return fetch(url,base,spec,(0,ff))
def nlayers(loc):return 1+max(int(n.split('layers.')[1].split('.')[0]) for n in loc if 'layers.' in n)
def main(a,b,R='256',step='4'):
    R,step=int(R),int(step);LA,LB=index(a),index(b);nA,nB=nlayers(LA),nlayers(LB)
    gB={};shapes={}
    for lb in range(nB):gB[lb],shapes['B']=gate(LB,lb,R);print('B layer',lb,flush=True)
    rng=np.random.default_rng(0);res=[]
    for la in range(0,nA,step):
        A,shapes['A']=gate(LA,la,R);d=min(A.shape[1],gB[0].shape[1]);r=min(A.shape[0],gB[0].shape[0])
        An=torch.nn.functional.normalize(A[:r,:d],dim=1);row=[]
        for lb in range(nB):
            Bn=torch.nn.functional.normalize(gB[lb][:r,:d],dim=1)
            diag=float((An*Bn).sum(1).mean());perm=torch.from_numpy(rng.permutation(r))
            null=float((An*Bn[perm]).sum(1).abs().mean());row.append((diag,null))
        sc=[x[0] for x in row]
        if a==b:sc[la]=-1.0   # self-scan: exclude the trivial diagonal, look for repeated blocks
        best=int(np.argmax(sc))
        res.append(dict(la=la,best_lb=best,offset=best-la,best_diag=row[best][0],null_at_best=row[best][1],
                        median_diag_other=float(np.median([x[0] for i,x in enumerate(row) if i!=best]))))
        print(res[-1],flush=True)
    out=dict(A=a,B=b,nA=nA,nB=nB,shapeA=shapes['A'],shapeB=shapes['B'],R=R,d_used=d,layers=res)
    json.dump(out,open(OUT/f"{a.replace('/','_')}__{b.replace('/','_')}.json",'w'),indent=1)
if __name__=='__main__':main(*sys.argv[1:])

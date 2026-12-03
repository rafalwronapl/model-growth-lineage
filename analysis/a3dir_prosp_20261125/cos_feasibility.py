"""0-forward feasibility: highest cos(w_j, w_copy) in the copy's child layer among the A3-DIR pool (lineage excluded)."""
import json,sys,numpy as np,torch
from pathlib import Path
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D));import a3dir as A
from safetensors import safe_open
out={}
for fam in A.FAM:
    F=A.FAM[fam];ps=A.pairs_for(fam);m=A.ROOT/'models'/F['child'];idx=json.load(open(m/'model.safetensors.index.json'))['weight_map']
    ex={}
    for p in ps:
        l,n=A.parse(p['copy']);ex.setdefault(l,set()).add(n)
        if p['twin'] is not None:ex[l].add(p['twin'])
        if F['excl_range']:ex[l]|=set(range(*F['excl_range']))
    rows=[]
    for l in sorted(ex):
        k=f'model.layers.{l}.mlp.down_proj.weight'
        with safe_open(str(m/idx[k]),'pt') as f:W=f.get_tensor(k).float()
        Wn=W/W.norm(dim=0,keepdim=True)
        for p in ps:
            lc,n=A.parse(p['copy'])
            if lc!=l:continue
            c=(Wn[:,n]@Wn);c[list(ex[l])]=-2;t=torch.sort(c,descending=True).values
            rows.append(dict(copy=p['copy'],top1=float(t[0]),top3=float(t[2]),top64=float(t[63])))
        del W,Wn
    out[fam]=dict(rows=rows,median_top1=float(np.median([r['top1'] for r in rows])),median_top3=float(np.median([r['top3'] for r in rows])),median_top64=float(np.median([r['top64'] for r in rows])))
    print(fam,{k:v for k,v in out[fam].items() if k!='rows'},flush=True)
json.dump(out,open(D/'cos_feasibility.json','w'),indent=1)

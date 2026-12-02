"""Audit test B-cos: are width copies just unbroken symmetry?
For every parent neuron with an old-slot copy and a best new-block copy (gate cos>=0.4) in the child:
cos(old, new) vs cos(old, parent) and cos(new, parent), for gate, up and down (row/column).
Unbroken symmetry: old~new much closer to each other than to the parent (they moved together).
Independent drift: copy-copy <= copy-parent (star topology, as in the depth triangle test).
Usage: python -m atlas.copy_symmetry <parent> <child>
"""
import sys,json
from pathlib import Path
import torch
from atlas.lineage import index
from atlas.remote_weight_search import fetch
F=torch.nn.functional
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage'
def rowv(loc,l,kind,n):
    nm=[k for k in loc if k.endswith(f'layers.{l}.mlp.{kind}_proj.weight')][0];url,base,spec=loc[nm]
    if kind!='down':return fetch(url,base,spec,rows=(n,n+1))[0]
    return None
def main(p='Qwen/Qwen2.5-14B',c='Qwen/Qwen2.5-32B'):
    LP,LC=index(p),index(c);src=json.load(open(OUT/f"copy_fate_{p.replace('/','_')}__{c.replace('/','_')}.json"))
    rows=[]
    for r in src:
        old=r['copies'][0];new=[x for x in r['copies'][1:] if x['gate_cos']>=0.4]
        if not new:continue
        nb=max(new,key=lambda x:x['gate_cos']);lp,n=map(int,r['parent'][1:].split('N'));lo,no=map(int,old['neuron'][1:].split('N'));ln,nn=map(int,nb['neuron'][1:].split('N'))
        res=dict(parent=r['parent'],concept=r['concept'],old=old['neuron'],new=nb['neuron'])
        for kind in ('gate','up'):
            P=rowv(LP,lp,kind,n);O=rowv(LC,lo,kind,no);N=rowv(LC,ln,kind,nn);d=min(len(P),len(O))
            cs=lambda a,b:round(float(F.cosine_similarity(a[:d],b[:d],0)),3)
            res[kind]=dict(old_new=cs(O,N),old_parent=cs(O,P),new_parent=cs(N,P))
        rows.append(res);print(res,flush=True)
    json.dump(rows,open(OUT/f"copy_symmetry_{p.replace('/','_')}__{c.replace('/','_')}.json",'w'),indent=1)
    import numpy as np
    for kind in ('gate','up'):
        on=np.array([x[kind]['old_new'] for x in rows]);op=np.array([x[kind]['old_parent'] for x in rows]);np_=np.array([x[kind]['new_parent'] for x in rows])
        print(kind,'median old-new',round(float(np.median(on)),3),'old-parent',round(float(np.median(op)),3),'new-parent',round(float(np.median(np_)),3),'frac old-new > max(copy-parent)',round(float(np.mean(on>np.maximum(op,np_))),2))
if __name__=='__main__':main(*sys.argv[1:])

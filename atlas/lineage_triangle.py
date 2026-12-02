"""Triangle test: grown (parent -> copies) or pruned (big -> small)?
For every parent layer l with several copies in the child, compare cos(parent, copy_k) with cos(copy_j, copy_k).
Growth from the parent: copies drift independently from a common origin, so parent<->copy is comparable
to or larger than copy<->copy. Pruning: the small model equals ONE copy (possibly fine-tuned), so it is
close to one copy and the copies are as close to each other as they are to it.
Usage: python -m atlas.lineage_triangle [parent] [child] [map like 8-23:0,16,32] [R=256]
"""
import sys,json,itertools
from pathlib import Path
import torch
from atlas.lineage import index,gate
F=torch.nn.functional
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage'
def cos(a,b,d):return float((F.normalize(a[:,:d],dim=1)*F.normalize(b[:,:d],dim=1)).sum(1).mean())
def main(p='Qwen/Qwen3.5-9B-Base',c='Qwen/Qwen3.5-27B',spec='8-23:0,16,32',R='256'):
    R=int(R);LP,LC=index(p),index(c);rng,offs=spec.split(':');a,b=map(int,rng.split('-'));offs=list(map(int,offs.split(',')))
    rows=[]
    for l in range(a,b+1):
        P,_=gate(LP,l,R);C={o:gate(LC,l+o,R)[0] for o in offs};d=min(P.shape[1],C[offs[0]].shape[1])
        r=dict(l=l,parent_copy={o:round(cos(P,C[o],d),3) for o in offs},copy_copy={f'{i}-{j}':round(cos(C[i],C[j],d),3) for i,j in itertools.combinations(offs,2)})
        rows.append(r);print(r,flush=True)
    json.dump(rows,open(OUT/f"triangle_{p.replace('/','_')}__{c.replace('/','_')}.json",'w'),indent=1)
if __name__=='__main__':main(*sys.argv[1:])

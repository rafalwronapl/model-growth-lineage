"""What do the early depth copies do? (Qwen3.5 9B->27B, mid-layer writers with 3 copies)
For each triple: project each copy's down_proj column through final-norm gain x unembedding (streamed in
row chunks) and list the top-8 promoted and suppressed tokens; also the parent's. Weights only.
Output: analysis/atlas/lineage/copy_roles_q35.json and .md
"""
import json,collections
from pathlib import Path
import torch
from transformers import AutoTokenizer
from atlas.lineage import index
from atlas.remote_weight_search import fetch
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage'
def T(loc,s):return loc[[n for n in loc if n.endswith(s)][0]]
def main(parent='Qwen/Qwen3.5-9B-Base',child='Qwen/Qwen3.5-27B'):
    R=json.load(open(OUT/'copy_fate_Qwen_Qwen3.5-9B-Base__Qwen_Qwen3.5-27B_mid.json'))
    by=collections.defaultdict(list)
    for r in R:by[(r['parent'],r['concept'])].append(r)
    tri={k:v for k,v in by.items() if len(v)==3}
    LP,LC=index(parent),index(child);tok=AutoTokenizer.from_pretrained(child)
    cols={};pcols={}
    for (p,c),rs in tri.items():
        lp,n=map(int,p[1:].split('N'))
        pcols[p]=None
        for x in rs:
            nm=x['copies'][0]['neuron'];l,k=map(int,nm[1:].split('N'));cols[nm]=(l,k)
    def gather(loc,want):
        out={}
        for nm,(l,k) in want.items():
            D=fetch(*T(loc,f'layers.{l}.mlp.down_proj.weight'));out[nm]=D[:,k].clone();del D
        return out
    vc=gather(LC,cols);vp=gather(LP,{p:tuple(map(int,p[1:].split('N'))) for p in pcols})
    def lens(loc,vecs):
        g=fetch(*T(loc,'model.norm.weight'));g=1+g if g.abs().mean()<0.5 else g
        url,base,spec=T(loc,'lm_head.weight') if any(n.endswith('lm_head.weight') for n in loc) else T(loc,'embed_tokens.weight')
        V=spec['shape'][0];names=list(vecs);M=torch.stack([vecs[n] for n in names],1)*g[:,None]   # (d,k)
        sc=torch.empty(V,len(names))
        for r0 in range(0,V,16384):
            r1=min(V,r0+16384);sc[r0:r1]=fetch(url,base,spec,(r0,r1))@M
        sc=(sc-sc.mean(0))/sc.std(0)
        return {n:dict(up=[tok.decode([int(i)]) for i in torch.topk(sc[:,j],8).indices],down=[tok.decode([int(i)]) for i in torch.topk(-sc[:,j],8).indices]) for j,n in enumerate(names)}
    lc=lens(LC,vc);lpp=lens(LP,vp);rows=[];md=['# Role kopii głębokości (Qwen3.5 9B→27B)','','| rodzic | pojęcie | rodzic ↑ | kopia1 ↑ | kopia2 ↑ | kopia3 ↑ |','|---|---|---|---|---|---|']
    for (p,c),rs in sorted(tri.items()):
        cs=[x['copies'][0]['neuron'] for x in rs];rows.append(dict(parent=p,concept=c,parent_lens=lpp[p],copies={n:lc[n] for n in cs}))
        f=lambda d:' '.join(repr(t) for t in d['up'][:5])
        md.append(f"| {p} | {c} | {f(lpp[p])} | {f(lc[cs[0]])} | {f(lc[cs[1]])} | {f(lc[cs[2]])} |")
    json.dump(rows,open(OUT/'copy_roles_q35.json','w'),indent=1);(OUT/'copy_roles_q35.md').write_text('\n'.join(md),encoding='utf-8');print('\n'.join(md[:14]))
if __name__=='__main__':main()

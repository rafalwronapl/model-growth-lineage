"""Fate of copied neurons after depth+width upscaling (default Qwen2.5-14B -> Qwen2.5-32B), weights only.

For every top writer neuron of the parent (analysis/atlas/remote/<parent>.json, concepts she/he/is/are/yes/no/____):
 - depth map la -> lb (from the lineage scan: la<16 -> la ; 16<=la<32 -> la and la+16 ; la>=32 -> la+16);
 - width copies in lb: the old slot n, plus every new-block neuron (index >= ff_parent) whose gate row has
   cos >= 0.2 with the parent's gate row n (best matches);
 - for the parent neuron and each copy: z-score of what the output column writes for EVERY concept
   (same scoring as remote_weight_search), gate cosine to the parent, and down-column cosine to the parent.
Question: does the function survive in one copy, both, or neither; do copies split the function (subfunctionalisation)?
Output: analysis/atlas/lineage/copy_fate_<parent>__<child>.json + .md
Usage: python -m atlas.copy_fate [parent] [child]
"""
import sys,json
from pathlib import Path
import torch
from transformers import AutoTokenizer
from atlas.lineage import index,gate_full
from atlas.remote_weight_search import fetch,CONCEPTS
F=torch.nn.functional
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'lineage'
def lens(repo,loc):
    tok=AutoTokenizer.from_pretrained(repo)
    head=[n for n in loc if n.endswith('lm_head.weight')] or [n for n in loc if n.endswith('embed_tokens.weight')]
    g=fetch(*loc[[n for n in loc if n.endswith('model.norm.weight')][0]])
    url,base,spec=loc[head[0]];V,d=spec['shape']
    ids={c:sorted({t[0] for t in (tok(s,add_special_tokens=False)['input_ids'] for s in v) if len(t)==1}) for c,v in CONCEPTS.items()}
    ids={c:v for c,v in ids.items() if v}
    C=torch.zeros(d,d,dtype=torch.float64);m=torch.zeros(d,dtype=torch.float64);cv={c:torch.zeros(d,dtype=torch.float64) for c in ids}
    for r0 in range(0,V,8192):
        r1=min(V,r0+8192);W=(fetch(url,base,spec,(r0,r1))*g).double();C+=W.T@W;m+=W.sum(0)
        for c,v in ids.items():
            s=[i-r0 for i in v if r0<=i<r1]
            if s:cv[c]+=W[s].sum(0)
    m/=V;C=(C/V-torch.outer(m,m)).float();cv={c:(cv[c]/len(ids[c])-m).float() for c in ids}
    def z(D):  # D (d, k) output columns -> dict concept -> (k,)
        sd=((C@D)*D).sum(0).clamp_min(1e-12).sqrt();return {c:(v@D)/sd for c,v in cv.items()}
    return z
def T(loc,s):return fetch(*loc[[n for n in loc if n.endswith(s)][0]])
def main(parent='Qwen/Qwen2.5-14B',child='Qwen/Qwen2.5-32B',spec='0-15:0;16-31:0,16;32-47:16',src_tag='',per='4',out_tag=''):
    dm={}
    for part in spec.split(';'):
        rg,offs=part.split(':');a,b=map(int,rg.split('-'))
        for l in range(a,b+1):dm[l]=[l+int(o) for o in offs.split(',')]
    LP,LC=index(parent),index(child);zP,zC=lens(parent,LP),lens(child,LC);print('lenses ready',flush=True)
    src=json.load(open(ROOT/'analysis'/'atlas'/'remote'/(parent.replace('/','__')+src_tag+'.json')))['concepts']
    targets=sorted({(int(x['neuron'][1:].split('N')[0]),int(x['neuron'].split('N')[1]),c) for c,v in src.items() for x in v[:int(per)]})
    bylayer={}
    for la,n,c in targets:bylayer.setdefault(la,[]).append((n,c))
    rows=[]
    for la,lst in sorted(bylayer.items()):
        lbs=dm[la]
        gP=gate_full(LP,la);dP=T(LP,f'layers.{la}.mlp.down_proj.weight');ffP=gP.shape[0]   # gate_full: also fused gate_up_proj (Phi-3)
        for lb in lbs:
            gC=gate_full(LC,lb);dC=T(LC,f'layers.{lb}.mlp.down_proj.weight')
            for n,c in lst:
                dd=min(gC.shape[1],gP.shape[1]);cos=F.normalize(gC[:,:dd],dim=1)@F.normalize(gP[n,:dd],dim=0)
                cand=[n]+[int(j) for j in torch.nonzero(cos[ffP:]>=0.2).flatten()+ffP]
                cand=cand[:6];zp=zP(dP[:,[n]]);zc=zC(dC[:,cand])
                dcos=F.normalize(dC[:dd,cand],dim=0).T@F.normalize(dP[:dd,n],dim=0)
                r=dict(concept=c,parent=f'L{la}N{n}',parent_z={k:round(float(v[0]),1) for k,v in zp.items()},copies=[])
                for i,j in enumerate(cand):
                    r['copies'].append(dict(neuron=f'L{lb}N{j}',block='old' if j<ffP else 'new',gate_cos=round(float(cos[j]),3),down_cos=round(float(dcos[i]),3),
                                            z={k:round(float(v[i]),1) for k,v in zc.items()}))
                rows.append(r);print(c,r['parent'],r['parent_z'][c],[(x['neuron'],x['block'],x['gate_cos'],x['z'][c]) for x in r['copies']],flush=True)
            del gC,dC
        json.dump(rows,open(OUT/f"copy_fate_{parent.replace('/','_')}__{child.replace('/','_')}{out_tag}.json",'w'),indent=1)
    L=['# Copy fate','','| concept | parent | z parent | copy | block | gate cos | down cos | z copy (same concept) | strongest other concept in copy |','|---|---|---|---|---|---|---|---|---|']
    for r in rows:
        for x in r['copies']:
            oth=max(((k,v) for k,v in x['z'].items() if k!=r['concept']),key=lambda t:abs(t[1]))
            L.append(f"| {r['concept']} | {r['parent']} | {r['parent_z'][r['concept']]} | {x['neuron']} | {x['block']} | {x['gate_cos']} | {x['down_cos']} | {x['z'][r['concept']]} | {oth[0]} {oth[1]} |")
    (OUT/f"copy_fate_{parent.replace('/','_')}__{child.replace('/','_')}{out_tag}.md").write_text('\n'.join(L),encoding='utf-8')
if __name__=='__main__':main(*sys.argv[1:])

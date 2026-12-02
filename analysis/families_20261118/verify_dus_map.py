"""Cheap weight check of the depth-up-scaling layer map (NOT RUN at creation; run later, BelowNormal, 1 thread, <1 GB RAM).
For every child layer j and parent layer i: cosine of (a) input_layernorm.weight, (b) post_attention_layernorm.weight,
(c) the first R rows of mlp.gate_proj.weight read through safe_open.get_slice (never a full tensor / full model).
Same neuron index assumed (intermediate_size equal in all three pairs; asserted). Output: dus_map_<pair>.json next to this file:
argmax parent per child layer, its cos, 2nd best, and agreement with the hypothesised map of PLAN.md section 2.
Usage: python analysis/families_20261118/verify_dus_map.py [Yi|Falcon3|SOLAR] [R=256]
"""
import sys,json,time
from pathlib import Path
import torch
from safetensors import safe_open
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
PAIRS={'Yi':('Yi-6B','Yi-9B'),'Falcon3':('Falcon3-7B-Base','Falcon3-10B-Base'),'SOLAR':('Mistral-7B-v0.1','SOLAR-10.7B-v1.0')}
def hyp(pair,j):  # PLAN.md section 2; Yi block start 12 and Falcon3 block start 16 are hypotheses to be confirmed here
    if pair=='Yi':return j if j<28 else j-16
    if pair=='Falcon3':return j if j<28 else j-12
    return j if j<24 else j-16
class W:
    def __init__(s,m):
        s.k={}
        for f in sorted((ROOT/'models'/m).glob('*.safetensors')):
            with safe_open(str(f),'pt') as h:
                for k in h.keys():s.k[k]=f
    def rows(s,k,r=None):
        with safe_open(str(s.k[k]),'pt') as h:
            sl=h.get_slice(k);return (sl[:r] if r else sl[:]).float().flatten()
def feats(w,l,R):
    p=f'model.layers.{l}.'
    return [w.rows(p+'input_layernorm.weight'),w.rows(p+'post_attention_layernorm.weight'),w.rows(p+'mlp.gate_proj.weight',R)]
def main(pair='Yi',R='256'):
    R=int(R);a,b=PAIRS[pair]
    ca=json.load(open(ROOT/'models'/a/'config.json'));cb=json.load(open(ROOT/'models'/b/'config.json'))
    assert ca['intermediate_size']==cb['intermediate_size'] and ca['hidden_size']==cb['hidden_size']
    wa,wb=W(a),W(b);LA,LB=ca['num_hidden_layers'],cb['num_hidden_layers']
    FA=[feats(wa,i,R) for i in range(LA)];res=[]
    cos=lambda x,y:float(torch.nn.functional.cosine_similarity(x,y,0))
    for j in range(LB):
        fb=feats(wb,j,R)
        C=torch.tensor([[cos(x,y) for x,y in zip(FA[i],fb)] for i in range(LA)])
        g=C[:,2];o=torch.argsort(g,descending=True)
        res.append(dict(child=j,best_parent=int(o[0]),gate_cos=float(g[o[0]]),second=int(o[1]),gate_cos2=float(g[o[1]]),
                        ln_in_cos=float(C[o[0],0]),ln_post_cos=float(C[o[0],1]),hyp=hyp(pair,j),agree=int(o[0])==hyp(pair,j)))
        print(res[-1],flush=True)
    s=dict(pair=pair,parent=a,child=b,R=R,agree=sum(r['agree'] for r in res),n=LB,layers=res,finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT/f'dus_map_{pair}.json').write_text(json.dumps(s,indent=1),encoding='utf-8')
if __name__=='__main__':
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    torch.set_num_threads(1);main(*sys.argv[1:])

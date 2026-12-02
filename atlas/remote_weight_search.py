"""Weight-only concept search on LARGE models without downloading whole checkpoints.

Uses HTTP range requests on Hugging Face safetensors files: reads each file header, then fetches only
the tensors needed (final norm, unembedding in row chunks, and down_proj of the last K layers).
Memory-light: covariance of the unembedding is accumulated chunk by chunk.
Same scoring as atlas/weight_search.py. Output: analysis/atlas/remote/<repo>.json
Usage: python -m atlas.remote_weight_search <repo> [window='all'|'every:N'|last_k] [top=8] [lo hi] [tag]
Window (fix 2026-11-08): the old default (last 10 layers ~ last 25%) could only find late-layer neurons, which
produced an artefact "specialisation in the last layers". Default is now 'all'; 'every:N' samples layers uniformly
(last layer always included). The JSON records 'window' and 'layers_scanned'.
"""
import os
import sys,json,struct
from pathlib import Path
import numpy as np,torch,requests
from huggingface_hub import hf_hub_url,HfApi
from transformers import AutoTokenizer,AutoConfig
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'analysis'/'atlas'/'remote';OUT.mkdir(parents=True,exist_ok=True)
CONCEPTS={'female':[' she',' her',' herself',' She',' Her'],'male':[' he',' his',' him',' himself',' He',' His'],
 'singular_verb':[' is',' was',' has',' does'],'plural_verb':[' are',' were',' have',' do'],
 'yes':[' yes',' Yes',' YES'],'no':[' no',' No',' NO'],'blank':['____',' ____',' ___','___']}
DT={'BF16':(2,'bf16'),'F16':(2,np.float16),'F32':(4,np.float32)}
S=requests.Session()
try:
    from huggingface_hub import get_token
    _t=get_token()
    if _t:S.headers['Authorization']=f'Bearer {_t}'
except Exception:pass
def header(url):
    n=struct.unpack('<Q',S.get(url,headers={'Range':'bytes=0-7'}).content)[0]
    h=json.loads(S.get(url,headers={'Range':f'bytes=8-{7+n}'}).content);return h,8+n
def fetch(url,base,spec,rows=None):
    dt=spec['dtype'];isz=DT[dt][0];a,b=spec['data_offsets'];shape=spec['shape']
    if rows is not None:
        r0,r1=rows;row=int(np.prod(shape[1:]))*isz;a2=a+r0*row;b2=a+r1*row;shape=[r1-r0]+shape[1:];a,b=a2,b2
    raw=S.get(url,headers={'Range':f'bytes={base+a}-{base+b-1}'}).content
    if dt=='BF16':
        x=np.frombuffer(raw,dtype=np.uint16).astype(np.uint32)<<16;t=torch.from_numpy(x.view(np.float32).copy())
    else:t=torch.from_numpy(np.frombuffer(raw,dtype=DT[dt][1]).astype(np.float32))
    return t.reshape(shape)
def layer_window(L,k,lo=None,hi=None):
    """Which layers to scan. k: 'all' (every layer, default), 'every:N' (uniform sampling with step N, anchored so
    the LAST layer is always included), or an int (legacy: only the last k layers -> biased toward late depth).
    lo/hi (inclusive) override k. Returns a sorted list of layer indices."""
    if lo not in (None,'','None'):return list(range(int(lo),int(hi)+1))
    k=str(k)
    if k=='all':return list(range(L))
    if k.startswith('every:'):s=int(k.split(':')[1]);return sorted(range(L-1,-1,-s))
    return list(range(L-int(k),L))
def main(repo,k='all',top='8',lo=None,hi=None,tag=''):
    files=[f for f in HfApi().list_repo_files(repo) if f.endswith('.safetensors')]
    loc={}
    for f in files:
        url=hf_hub_url(repo,f);h,base=header(url)
        for name,spec in h.items():
            if name!='__metadata__':loc[name]=(url,base,spec)
    cfg=AutoConfig.from_pretrained(repo);tc=getattr(cfg,'text_config',cfg);L=tc.num_hidden_layers
    tok=AutoTokenizer.from_pretrained(repo)
    head=[n for n in loc if n.endswith('lm_head.weight')] or [n for n in loc if n.endswith('embed_tokens.weight')]
    norm=[n for n in loc if n.endswith('model.norm.weight') or n.endswith('language_model.norm.weight')][0]
    g=fetch(*loc[norm]);g=1+g if 'gemma' in repo.lower() else g
    url,base,spec=loc[head[0]];V,d=spec['shape']
    ids={c:sorted({t[0] for t in (tok(s,add_special_tokens=False)['input_ids'] for s in v) if len(t)==1}) for c,v in CONCEPTS.items()}
    ids={c:v for c,v in ids.items() if v}
    # checkpoint (2026-11-08 evening): <out>.partial.pt after the vocab pass and after every layer (tmp -> os.replace); resume skips done work
    CK=OUT/(repo.replace('/','__')+tag+'.partial.pt');sig=dict(repo=repo,k=str(k),lo=str(lo),hi=str(hi),ids=ids)
    st=None
    if CK.exists():
        try:
            st=torch.load(CK,weights_only=False)
            if st.get('sig')!=sig:print('partial signature mismatch, starting over',flush=True);st=None
        except Exception as e:print('partial unreadable, starting over',e,flush=True);st=None
    def save(st):
        tmp=CK.with_suffix('.tmp');torch.save(st,tmp);os.replace(tmp,CK)
    C=torch.zeros(d,d,dtype=torch.float64);m=torch.zeros(d,dtype=torch.float64);cv={c:torch.zeros(d,dtype=torch.float64) for c in ids}
    step=8192
    for r0 in (range(0,V,step) if st is None else []):
        r1=min(V,r0+step);W=(fetch(url,base,spec,(r0,r1))*g).double()
        C+=W.T@W;m+=W.sum(0)
        for c,v in ids.items():
            sel=[i-r0 for i in v if r0<=i<r1]
            if sel:cv[c]+=W[sel].sum(0)
    if st is None:
        m/=V;C=C/V-torch.outer(m,m);cv={c:(cv[c]/len(ids[c])-m).float() for c in ids};C=C.float()
        best={c:[] for c in ids};st=dict(sig=sig,C=C,cv=cv,best=best,done=[]);save(st)
    else:
        C,cv,best=st['C'],st['cv'],st['best'];print('resume: vocab stats loaded, layers done',st['done'],flush=True)
    top=int(top);rng_=layer_window(L,k,lo,hi);print('layers to scan',list(rng_),flush=True)
    for l in rng_:
        if l in st['done']:continue
        nm=[n for n in loc if n.endswith(f'layers.{l}.mlp.down_proj.weight')][0];D=fetch(*loc[nm])
        sd=((C@D)*D).sum(0).clamp_min(1e-12).sqrt()
        for c,v in cv.items():
            z=(v@D)/sd;vals,idx=torch.topk(z,5)
            best[c]+= [(float(a),l,int(n)) for a,n in zip(vals,idx)]
        del D;st['done'].append(l);save(st);print('layer',l,'done',flush=True)
    out={'repo':repo,'L':L,'window':str(k),'searched_layers':[int(rng_[0]),int(rng_[-1])],'layers_scanned':[int(x) for x in rng_],
         'concepts':{c:[dict(neuron=f'L{l}N{n}',depth=round(l/(L-1),2),z=round(s,1)) for s,l,n in sorted(v,reverse=True)[:top]] for c,v in best.items()}}
    json.dump(out,open(OUT/(repo.replace('/','__')+tag+'.json'),'w'),indent=1);CK.unlink(missing_ok=True)
    for c in ('female','male','singular_verb','plural_verb','no','yes','blank'):
        if c in out['concepts']:print(c,[(x['neuron'],x['depth'],x['z']) for x in out['concepts'][c][:4]])
if __name__=='__main__':main(*sys.argv[1:])

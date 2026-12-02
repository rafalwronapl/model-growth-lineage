"""Lineage on small pairs + embedding/tokenizer baseline (items 45, 46, 48 of DROGI_ODKRYC_2026-11-09).

Anonymous, generic HTTP client: the HF token / Authorization header set in remote_weight_search is REMOVED,
generic User-Agent, HfApi(token=False). Gated repos are read via public ungated mirrors (unsloth/*).
Neuron detector = atlas.lineage (gate_proj rows, diag vs permuted null), frozen rule from LEAD_CHECKS2 A:
  layer passes if best_diag > 5 * null_at_best; pair = SAME-INDEX INHERITANCE if > 50% of sampled A layers pass.
Baselines (one per pair, cheap):
  emb  = mean cosine of embed row t(A) vs row t(B) for token ids t in [1000,3000), dims truncated to min d,
         ratio vs permuted null (same rule shape: ratio > 5).
  tok  = fraction of A vocab entries with the same id in B (tokenizer.json); 1.0 = identical tokenizer.
Usage: python -m atlas.lineage_small pairs   |   python -m atlas.lineage_small baseline   (all pairs incl. 21 old)
Outputs: analysis/atlas/lineage/<A>__<B>.json (lineage format), analysis/atlas/lineage/baseline_emb_tok.json
"""
import sys,json,time
import numpy as np,torch,requests
import atlas.remote_weight_search as rws
rws.S.headers.pop('Authorization',None);rws.S.headers['User-Agent']='python-requests'
from huggingface_hub import HfApi,hf_hub_url
import atlas.lineage as L
from atlas.lineage import OUT
API=HfApi(token=False)
def index(repo):
    loc={}
    for f in API.list_repo_files(repo):
        if f.endswith('.safetensors'):
            url=hf_hub_url(repo,f);h,base=rws.header(url)
            for n,s in h.items():
                if n!='__metadata__' and 'vision' not in n:loc[n]=(url,base,s)
    return loc
def nlayers(loc):return 1+max(int(n.split('layers.')[1].split('.')[0]) for n in loc if '.mlp.' in n and 'layers.' in n)
L.index=index;L.nlayers=nlayers
NEW=[('Qwen/Qwen3-0.6B','Qwen/Qwen3-1.7B'),('Qwen/Qwen2.5-0.5B','Qwen/Qwen2.5-1.5B'),
     ('unsloth/Llama-3.2-1B','unsloth/Llama-3.2-3B'),('HuggingFaceTB/SmolLM2-360M','HuggingFaceTB/SmolLM2-1.7B'),
     ('unsloth/gemma-3-1b-pt','unsloth/gemma-3-4b-pt'),('Qwen/Qwen3.5-0.8B-Base','Qwen/Qwen3.5-2B-Base'),
     ('HuggingFaceTB/SmolLM2-135M','HuggingFaceTB/SmolLM2-360M'),('Qwen/Qwen2.5-1.5B','Qwen/Qwen2.5-3B')]
def fn(a,b):return OUT/f"{a.replace('/','_')}__{b.replace('/','_')}.json"
def pairs():
    log=open(OUT/'small_pairs.log','a')
    for a,b in NEW:
        if fn(a,b).exists():continue
        t=time.time()
        try:L.main(a,b,'256','2');msg=f'OK {a} {b} {time.time()-t:.0f}s'
        except Exception as e:msg=f'FAIL {a} {b} {type(e).__name__}: {e}'
        print(msg,flush=True);log.write(msg+'\n');log.flush()
def emb(loc):
    n=[k for k in loc if k.endswith('embed_tokens.weight')]
    url,base,spec=loc[n[0]];return rws.fetch(url,base,spec,(1000,3000))
def vocab(repo):
    try:
        r=requests.get(hf_hub_url(repo,'tokenizer.json'),headers={'User-Agent':'python-requests'},timeout=60)
        return r.json()['model']['vocab']
    except Exception:return None
def verdict(js):
    ok=[x['best_diag']>5*max(x['null_at_best'],1e-9) for x in js['layers']];return sum(ok),len(ok)
def baseline():
    out=OUT/'baseline_emb_tok.json';res=json.load(open(out)) if out.exists() else {}
    files=[p for p in sorted(OUT.glob('*__*.json')) if not p.name.startswith(('copy_','ffn_','triangle_'))]
    rng=np.random.default_rng(0)
    for p in files:
        js=json.load(open(p));a,b=js['A'],js['B']
        if a==b:continue
        k=f'{a}__{b}';ps,pn=verdict(js)
        if k in res:res[k].update(pass_layers=ps,n_layers=pn);continue
        a2={'google/gemma-3-1b-pt':'unsloth/gemma-3-1b-pt'}.get(a,a)
        try:
            EA,EB=emb(index(a)),emb(index(b));d=min(EA.shape[1],EB.shape[1])
            An=torch.nn.functional.normalize(EA[:,:d],dim=1);Bn=torch.nn.functional.normalize(EB[:,:d],dim=1)
            diag=float((An*Bn).sum(1).mean());perm=torch.from_numpy(rng.permutation(An.shape[0]))
            null=float((An*Bn[perm]).sum(1).abs().mean())
        except Exception as e:diag=null=None;print('emb fail',k,e,flush=True)
        va,vb=vocab(a),vocab(b)
        tok=None if not(va and vb) else sum(vb.get(t)==i for t,i in va.items())/len(va)
        res[k]=dict(pass_layers=ps,n_layers=pn,emb_diag=diag,emb_null=null,tok_same_id=tok)
        print(k,res[k],flush=True);json.dump(res,open(out,'w'),indent=1)
    json.dump(res,open(out,'w'),indent=1)
if __name__=='__main__':{'pairs':pairs,'baseline':baseline}[sys.argv[1]]()

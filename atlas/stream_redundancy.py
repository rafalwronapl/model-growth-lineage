"""Causal test of copy redundancy on CPU with layer streaming (no GPU, 16 GB RAM).

Prediction (from weights, copy_fate): in the upscaled child (Qwen2.5-32B) zeroing ONE copy of a parent neuron
hurts less than zeroing the parent in 14B; zeroing BOTH copies ~ the parent effect.
Method: only one decoder layer is in memory at a time (loaded from local safetensors, fp32). Prefix layers run on
the prompts once; from the first target layer on, all variants run together as slices of one big batch, each
slice with its own zero-set applied (last token, input of mlp.down_proj). Metric per concept on TEST prompts of
the atlas battery: margin(correct-wrong) change; for 'blank' the change of log p(correct capital) and blank mass.
Usage: python -m atlas.stream_redundancy <model_dir_name> <pairs_json|parent> [n_ctrl=10]
  child : variants per pair = base, old, new, both (+ n_ctrl random same-layer controls)
  parent: variants = base, parent neuron (+ controls)
Output: analysis/atlas/stream_redundancy/<model>.json
"""
import sys,json,time,re
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from transformers import AutoConfig,AutoTokenizer
from transformers.models.qwen2 import modeling_qwen2 as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas.tasks import build
OUT=ROOT/'analysis'/'atlas'/'stream_redundancy';OUT.mkdir(parents=True,exist_ok=True)
TASK={'female':'pronoun_so','male':'pronoun_so','yes':'yesno','no':'yesno','singular_verb':'sva_was','plural_verb':'sva_was','blank':'capital'}
class Shim:
    def __init__(s,tok):s.tok=tok
    def token_id(s,x):
        t=s.tok(x,add_special_tokens=False)['input_ids'];return t[0] if len(t)==1 else None
    def ids(s,texts):return [s.tok(t,add_special_tokens=False)['input_ids'] for t in texts]
class Weights:
    def __init__(s,path):
        s.keys={}
        for f in sorted(Path(path).glob('*.safetensors')):
            with safe_open(str(f),'pt') as h:
                for k in h.keys():s.keys[k]=f
    def get(s,k):
        with safe_open(str(s.keys[k]),'pt') as h:return h.get_tensor(k).float()
    def layer_sd(s,l):
        p=f'model.layers.{l}.';return {k[len(p):]:s.get(k) for k in s.keys if k.startswith(p)}
def main(model,spec,n_ctrl='10',only='',tag=''):
    n_ctrl=int(n_ctrl);torch.set_num_threads(4);path=ROOT/'models'/model
    cfg=AutoConfig.from_pretrained(path);cfg._attn_implementation='sdpa';tok=AutoTokenizer.from_pretrained(path);W=Weights(path)
    # variants: list of (concept, label, {layer:[neurons]})
    rng=np.random.default_rng(7);V=[];targets=[]
    if spec=='parent':
        src=json.load(open(ROOT/'analysis'/'atlas'/'lineage'/'copy_fate_Qwen_Qwen2.5-14B__Qwen_Qwen2.5-32B.json'))
        for r in src:
            l,n=map(int,r['parent'][1:].split('N'));targets.append((r['concept'],r['parent'],{l:[n]}))
    else:
        src=json.load(open(spec))
        for r in src:
            c=r['concept'];old=r['copies'][0];new=[x for x in r['copies'][1:] if x['gate_cos']>=0.4]
            if not new:continue
            nb=max(new,key=lambda x:x['gate_cos']);lo,no=map(int,old['neuron'][1:].split('N'));ln,nn=map(int,nb['neuron'][1:].split('N'))
            targets+= [(c,r['parent']+'|old',{lo:[no]}),(c,r['parent']+'|new',{ln:[nn]}),(c,r['parent']+'|both',{lo:[no]} if lo!=ln else {lo:[no,nn]})]
            if lo!=ln:targets[-1][2][ln]=[nn]
    for c,lab,z in targets:
        V.append((c,lab,z))
        for k in range(n_ctrl if lab.endswith(('old','new')) or spec=='parent' else 0):
            l=list(z)[0];V.append((c,lab+f'|ctrl{k}',{l:[int(rng.integers(cfg.intermediate_size))]}))
    concepts=sorted({c for c,_,_ in V});tasks=sorted({TASK[c] for c in concepts})
    if only:tasks=[t for t in tasks if t in only.split(',')]
    rows=[r for r in build(Shim(tok),max_per_task=48,tasks=tasks) if r['split']=='TEST']
    L0=min(l for _,_,z in V for l in z);print('variants',len(V),'first target layer',L0,'prompts',len(rows),flush=True)
    emb=torch.nn.Embedding.from_pretrained(W.get('model.embed_tokens.weight'));rot=Q.Qwen2RotaryEmbedding(cfg)
    layer=Q.Qwen2DecoderLayer(cfg,0).eval();norm=Q.Qwen2RMSNorm(cfg.hidden_size,eps=cfg.rms_norm_eps);norm.weight.data=W.get('model.norm.weight')
    head=W.get('lm_head.weight') if 'lm_head.weight' in W.keys else W.get('model.embed_tokens.weight')
    under=[i for t,i in tok.get_vocab().items() if set(tok.convert_tokens_to_string([t]).strip())=={'_'}]
    zero_slices=[]  # (slice, {layer:[n]}) filled per group
    def pre(module,args):
        h=args[0]
        for sl,z in zero_slices:
            ns=z.get(cur[0])
            if ns:h=h.clone();h[sl,-1][:,ns]=0
        return (h,)
    cur=[0];layer.mlp.down_proj.register_forward_pre_hook(pre)
    by={}
    for r in rows:by.setdefault((r['task'],len(r['ids'])),[]).append(r)
    res={};t0=time.time();outf=OUT/f'{model}{tag}.json'
    # incremental: one task at a time through all layers, results written after each task; resume skips done tasks
    old=json.load(open(outf)) if outf.exists() else {}
    summ=old.get('results',{}) if old.get('spec')==spec and old.get('partial') else {}
    done={v['task'] for v in summ.values()}
    for task in [t for t in tasks if t not in done]:
        groups=[(k,g) for k,g in by.items() if k[0]==task];H={};res={}
        with torch.inference_mode():
            for l in range(cfg.num_hidden_layers):
                layer.load_state_dict(W.layer_sd(l),strict=False);cur[0]=l
                for gi,((_,ln),g) in enumerate(groups):
                    if l==0:H[gi]=emb(torch.tensor([r['ids'] for r in g]))
                    x=H[gi]
                    if l==L0:
                        vs=[i for i,(c,_,_) in enumerate(V) if TASK[c]==task];x=torch.cat([x]*(1+len(vs)),0);H[('v',gi)]=vs
                    pos=torch.arange(x.shape[1])[None].expand(x.shape[0],-1);pe=rot(x,pos)
                    zero_slices.clear()
                    if l>=L0:
                        P=len(g)
                        for j,vi in enumerate(H[('v',gi)]):zero_slices.append((slice((j+1)*P,(j+2)*P),V[vi][2]))
                    out=layer(x,position_embeddings=pe);H[gi]=out[0] if isinstance(out,tuple) else out
                print(task,'layer',l,f'{time.time()-t0:.0f}s',flush=True)
            for gi,((_,ln),g) in enumerate(groups):
                h=norm(H[gi][:,-1]);lp=torch.log_softmax(h@head.T,-1);P=len(g)
                pid=torch.tensor([r['pos_id'] for r in g]);nid=torch.tensor([r['neg_id'] for r in g])
                for j,vi in enumerate([None]+H[('v',gi)]):
                    s_=lp[j*P:(j+1)*P];m=(s_.gather(1,pid[:,None])-s_.gather(1,nid[:,None]))[:,0]
                    key='base' if vi is None else V[vi][1];c='base' if vi is None else V[vi][0]
                    d=res.setdefault(key,dict(concept=c,margins=[],blank=[],lp=[],cls=[]))
                    d['cls']+=[r.get('cls',r.get('label','?')) for r in g]
                    d['margins']+=m.tolist();d['lp']+=s_.gather(1,pid[:,None])[:,0].tolist();d['blank']+=s_[:,under].exp().sum(1).tolist()
        del H
        b=np.array(res['base']['margins']);bb=np.mean(res['base']['blank']);bl=np.array(res['base']['lp'])
        for k,v in res.items():
            if k=='base':continue
            summ[k]=dict(task=task,concept=v['concept'],d_margin=float(np.mean(np.array(v['margins'])-b)),d_logp_correct=float(np.mean(np.array(v['lp'])-bl)),blank_before=float(bb),blank_after=float(np.mean(v['blank'])),
                by_class={c:float(np.mean([m-bm for m,bm,cc in zip(v['margins'],b,v['cls']) if cc==c])) for c in set(v['cls'])})
            if 'ctrl' not in k:print(k,round(summ[k]['d_margin'],3),flush=True)
        done.add(task)
        json.dump(dict(model=model,spec=spec,L0=L0,partial=len(done)<len(tasks),tasks_done=sorted(done),results=summ),open(outf,'w'),indent=1)
if __name__=='__main__':main(*sys.argv[1:])

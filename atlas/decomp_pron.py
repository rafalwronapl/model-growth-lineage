"""Decomposition of the zero-ablation margin change of pronoun neurons (Qwen2.5-14B parents) and of their copies
(Qwen2.5-32B old/new slots) into a direct term with FROZEN RMSNorm denominator and remainders (audit G, trop #1).

Per neuron n at layer l*, per prompt (last token), margin = logit(pos) - logit(neg) of the final readout:
  d_full        = margin after zeroing n (normal forward of all later layers)                        [forward]
  d_frozen_all  = same ablation, but the RMSNorm denominators of ALL later layers (input_layernorm,
                  post_attention_layernorm of l > l*) AND of the final norm are frozen to base values  [forward]
  a             = direct term through the final norm with frozen denominator (operator of POST046 A2
                  readout(fixed_denominator_from=base)):  -act_n * ((w_down_n * g) . (W_U[pos]-W_U[neg])) / rms(h_base)
  direct_full   = margin(norm(h_base - act_n w_down_n)) - margin_base   (direct path, real final denominator)
  b             = direct_full - a               (denominator effect of the final norm on the direct path)
  c             = d_full - direct_full          (everything that goes through later layers)
  c_comp        = d_frozen_all - a              (later-layer computation with all denominators frozen)
  c_denom_all   = d_full - d_frozen_all         (all denominator effects: later layers + final norm; CONTAINS b)
  c_denom_later = c_denom_all - b               (denominators of later layers only)
  identities: d_full = a + c_comp + c_denom_all ;  c = c_comp + c_denom_later  (so c_comp + c_denom_all = c + b)
Controls: per target neuron >= n_ctrl neurons of the same layer matched on mean |act| (last token, all prompts) and
||w_down|| (sum of |log ratio|), same variants. Prompts: fresh paper_gen pronoun_so (data/paper_L/pronoun_so.json
entities), per_class per spec, both classes (female/male), no selection on these prompts.
Compute: CPU, one decoder layer in memory (fp32). The base pass runs the full HF layer on whole sequences and caches,
for every layer >= first target layer, the base K/V of positions 0..T-2 and the last-token hidden; from the target
layer on only the LAST TOKEN of every variant is recomputed (positions < T-1 are untouched by a last-token ablation),
and the base slice is pushed through the same code and checked against the HF hidden at every layer (max abs diff
recorded; abort if > tol). The ablation at l* itself is exact algebra: h_last - act_n * w_down_n.
Usage: python -m atlas.decomp_pron <spec.json> [--which parent,child] [--threads 2] [--out decomp_pron] [--tol 2e-3]
       python -m atlas.decomp_pron summarize [out]      (no model; table + verdicts from the JSON)
Output: analysis/atlas/stream_redundancy/<out>.json (written after every neuron group; resume skips finished groups),
        analysis/atlas/stream_redundancy/<out>_cache_<model>.pt (base pass cache, reused on resume),
        docs/DEKOMPOZYCJA_32B_2026-11-08.md between <!-- AUTO-START --> and <!-- AUTO-END --> (progress table).
"""
import sys,json,time,argparse,hashlib,os
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from transformers import AutoConfig,AutoTokenizer
from transformers.models.qwen2 import modeling_qwen2 as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas.stream_redundancy import Shim,Weights
from atlas import paper_gen as G
OUT=ROOT/'analysis'/'atlas'/'stream_redundancy';OUT.mkdir(parents=True,exist_ok=True)
DOC=ROOT/'docs'/'DEKOMPOZYCJA_32B_2026-11-08.md'
def parse(s):l,n=map(int,s[1:].split('N'));return l,n
def sha(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
def log(*a):print(time.strftime('%H:%M:%S'),*a,flush=True)
class Stream:
    """One Qwen2 decoder layer in memory; full-sequence HF step for the base pass, last-token step with cached base K/V."""
    def __init__(s,path):
        s.cfg=AutoConfig.from_pretrained(path);s.cfg._attn_implementation='sdpa';s.W=Weights(path);assert s.cfg.model_type=='qwen2',s.cfg.model_type
        s.layer=Q.Qwen2DecoderLayer(s.cfg,0).eval();s.rot=Q.Qwen2RotaryEmbedding(s.cfg);s.eps=s.cfg.rms_norm_eps
        s.g=s.W.get('model.norm.weight');s.hkey='lm_head.weight' if 'lm_head.weight' in s.W.keys else 'model.embed_tokens.weight'   # rows read on demand (review 08.11 #1: no full fp32 vocab matrices)
        s.L=s.cfg.num_hidden_layers;s.ff=s.cfg.intermediate_size;s.d=s.cfg.hidden_size;s.nh=s.cfg.num_attention_heads;s.nkv=s.cfg.num_key_value_heads
        s.hd=s.layer.self_attn.head_dim;s.scaling=s.layer.self_attn.scaling;s.cur=-1;s.want=False;s.cap=None;s.wantkv=False;s.kv=None;s.cs={}
        s.layer.mlp.down_proj.register_forward_pre_hook(s._down);s.layer.self_attn.k_proj.register_forward_hook(s._k);s.layer.self_attn.v_proj.register_forward_hook(s._v)
        s.names=[k for k in s.layer.state_dict()]
    def _down(s,m,args):
        if s.want:s.cap=args[0][:,-1].detach().clone()
    def _k(s,m,i,o):
        if s.wantkv:s.kv[0]=o.detach()[:,:-1].clone()
    def _v(s,m,i,o):
        if s.wantkv:s.kv[1]=o.detach()[:,:-1].clone()
    def load(s,l):
        """In-place parameter copy (peak = one layer + one tensor, not two layers)."""
        sd=s.layer.state_dict();p=f'model.layers.{l}.';n=0
        for k in s.names:
            if p+k in s.W.keys:t=s.W.get(p+k);sd[k].copy_(t);del t;n+=1
        assert n>=9,(l,n);s.cur=l
    def rows(s,key,ids):
        """Selected rows of a vocab-sized matrix, read by slice (no full load)."""
        ids=[int(i) for i in ids];u=sorted(set(ids));pos={t:i for i,t in enumerate(u)}
        with safe_open(str(s.W.keys[key]),'pt') as h:
            sl=h.get_slice(key);R=torch.stack([sl[t:t+1][0].float() for t in u])
        return R[torch.tensor([pos[t] for t in ids])]
    def embed(s,ids2d):
        flat=ids2d.reshape(-1).tolist();return s.rows('model.embed_tokens.weight',flat).view(*ids2d.shape,s.d)
    def cossin(s,T):
        if T not in s.cs:
            c,si=s.rot(torch.zeros(1,1,s.d),torch.arange(T)[None]);s.cs[T]=(c[0],si[0])  # (T,hd)
        return s.cs[T]
    def step_full(s,x):
        c,si=s.cossin(x.shape[1]);out=s.layer(x,position_embeddings=(c[None].expand(x.shape[0],-1,-1),si[None].expand(x.shape[0],-1,-1)))
        return out[0] if isinstance(out,tuple) else out
    @staticmethod
    def rh(x):return torch.cat((-x[...,x.shape[-1]//2:],x[...,:x.shape[-1]//2]),-1)
    def rms(s,x,w,frozen,bvar):
        var=x.pow(2).mean(-1)
        v=var if frozen is None else torch.where(frozen,bvar,var)
        return w*(x*torch.rsqrt(v+s.eps)[:,None]),var
    def step_last(s,x,Kb,Vb,T,frozen=None,bvar=None):
        """x (R,d) last-token hidden entering the current layer; Kb,Vb (R,T-1,nkv*hd) base pre-rotary K/V of positions
        0..T-2; frozen (R,) bool rows with frozen denominators; bvar dict in/post -> (R,) base variances. Returns the
        new last-token hidden and the (unfrozen) variances of the two norms for base recording."""
        L=s.layer;A=L.self_attn;R=x.shape[0];c,si=s.cossin(T)
        h,var_in=s.rms(x,L.input_layernorm.weight,frozen,None if bvar is None else bvar['in'])
        q=torch.nn.functional.linear(h,A.q_proj.weight,A.q_proj.bias).view(R,s.nkv,s.nh//s.nkv,s.hd)
        k=torch.nn.functional.linear(h,A.k_proj.weight,A.k_proj.bias).view(R,s.nkv,s.hd);v=torch.nn.functional.linear(h,A.v_proj.weight,A.v_proj.bias).view(R,s.nkv,s.hd)
        cl,sl=c[T-1],si[T-1];q=q*cl+s.rh(q)*sl;k=k*cl+s.rh(k)*sl
        Kb=Kb.view(R,T-1,s.nkv,s.hd);Kr=Kb*c[:T-1,None]+s.rh(Kb)*si[:T-1,None]
        K=torch.cat([Kr,k[:,None]],1);V=torch.cat([Vb.view(R,T-1,s.nkv,s.hd),v[:,None]],1)      # (R,T,nkv,hd)
        sc=torch.einsum('rgkd,rtgd->rgkt',q,K)*s.scaling;p=torch.softmax(sc,-1)
        o=torch.einsum('rgkt,rtgd->rgkd',p,V).reshape(R,s.nh*s.hd);x=x+torch.nn.functional.linear(o,A.o_proj.weight)
        h2,var_post=s.rms(x,L.post_attention_layernorm.weight,frozen,None if bvar is None else bvar['post'])
        m=L.mlp.down_proj(L.mlp.act_fn(L.mlp.gate_proj(h2))*L.mlp.up_proj(h2))
        return x+m,var_in,var_post
    def margin(s,h,du,bvar=None):
        """(R,d) final hidden, (R,d) W_U[pos]-W_U[neg]; frozen final denominator when bvar (R,) given."""
        var=h.pow(2).mean(-1) if bvar is None else bvar
        return ((s.g*h)*du).sum(-1)*torch.rsqrt(var+s.eps)
# ---------------------------------------------------------------- base pass (full HF layers) -> cache
def base_pass(S,rows,tlayers,ntargets,spec,cache_f):
    """Run all prompts through all layers once. Cache per layer >= L0: base K/V (positions 0..T-2) and last-token hidden
    entering the layer; at target layers: activations of all neurons (last token), ||w_down||, matched controls and
    the w_down columns of targets+controls; final hidden, base margins. ntargets: {layer:[neuron ids]}."""
    if cache_f.exists():
        try:
            c=torch.load(cache_f)
            if c['key']==spec['_key'] and c.get('model')==spec['_model'] and set(c['act'])==set(tlayers):log('cache loaded',cache_f.name);return c
            log('cache key/model/layers mismatch -> recompute')
        except Exception as ex:log('cache unreadable -> recompute',repr(ex))
    L0=min(tlayers);P=len(rows);by={}
    for i,r in enumerate(rows):by.setdefault(len(r['ids']),[]).append(i)
    H={T:S.embed(torch.tensor([rows[i]['ids'] for i in idx])) for T,idx in by.items()}
    C=dict(key=spec['_key'],model=spec['_model'],L0=L0,by={T:idx for T,idx in by.items()},kv={},hin={},act={},wnorm={},ctrl={},wcols={},t0=time.time())
    t0=time.time()
    with torch.inference_mode():
        for l in range(S.L):
            S.load(l);S.want=l in tlayers;S.wantkv=l>L0;acts={}
            if l>=L0:C['hin'][l]=torch.zeros(P,S.d)
            for T,idx in by.items():
                if l>=L0:C['hin'][l][idx]=H[T][:,-1]
                if l>L0:S.kv=[None,None]
                H[T]=S.step_full(H[T])
                if l>L0:C['kv'].setdefault(l,{})[T]=(S.kv[0],S.kv[1]);S.kv=None
                if S.want:acts[T]=S.cap
            S.want=False;S.wantkv=False
            if l in tlayers:
                A=torch.zeros(P,S.ff)
                for T,idx in by.items():A[idx]=acts[T]
                Wd=S.layer.mlp.down_proj.weight;wn=Wd.norm(dim=0);C['act'][l]=A;C['wnorm'][l]=wn
                am=A.abs().mean(0);tg=ntargets[l];excl=set(tg);cols={}
                for n in tg:
                    dist=(torch.log(am.clamp_min(1e-6)/am[n].clamp_min(1e-6)).abs()+torch.log(wn/wn[n]).abs()).numpy().astype(float)
                    dist[list(excl)]=np.inf;order=np.argsort(dist)[:spec['n_ctrl']];C['ctrl'][(l,n)]=[int(j) for j in order];cols[n]=Wd[:,n].clone()
                    for j in order:cols[int(j)]=Wd[:,int(j)].clone()
                C['wcols'][l]=cols
                log(f'target layer {l}: |act| targets',{f'N{n}':round(float(am[n]),3) for n in tg},'ctrl |act| range',{f'N{n}':(round(float(am[C["ctrl"][(l,n)]].min()),3),round(float(am[C["ctrl"][(l,n)]].max()),3)) for n in tg})
            if l%8==0 or l==S.L-1:log(f'base layer {l} {time.time()-t0:.0f}s')
        hf=torch.zeros(P,S.d)
        for T,idx in by.items():hf[idx]=H[T][:,-1]
        du=S.rows(S.hkey,[r['pos_id'] for r in rows])-S.rows(S.hkey,[r['neg_id'] for r in rows])
        C['hfin']=hf;C['du']=du;C['margin_base']=S.margin(hf,du);C['var_fin']=hf.pow(2).mean(-1);C['seconds']=time.time()-t0
    tmp=cache_f.with_suffix('.tmp');torch.save(C,tmp);os.replace(tmp,cache_f);log('cache saved',cache_f.name,f'{cache_f.stat().st_size/1e6:.0f} MB',f'{C["seconds"]:.0f}s');return C
# ---------------------------------------------------------------- one neuron group (target + its controls)
def run_group(S,C,rows,l0,variants,chunk_rows,tol):
    """variants: list of (label, [(neuron, factor)], frozen:bool). Zero-ablation at l0 by algebra on the base output of l0,
    then last-token streaming through l0+1..L-1 with per-row frozen denominators. Returns per-variant margins (V,P) and
    the self-check record."""
    P=len(rows);V=len(variants);by=C['by'];hout=C['hin'][l0+1] if l0+1<S.L else C['hfin'];A=C['act'][l0];cols=C['wcols'][l0]
    X=torch.stack([hout-sum(A[:,n][:,None]*f*cols[n][None] for n,f in ed) for _,ed,_ in variants])   # (V,P,d)
    fro=torch.tensor([f for _,_,f in variants]);check=[];t0=time.time()
    with torch.inference_mode():
        for l in range(l0+1,S.L):
            S.load(l)
            for T,idx in by.items():
                idx_t=torch.tensor(idx);Kb,Vb=C['kv'][l][T];xb=C['hin'][l][idx_t]
                yb,vin,vpost=S.step_last(xb,Kb,Vb,T);ref=(C['hin'][l+1] if l+1<S.L else C['hfin'])[idx_t]
                err=float((yb-ref).abs().max());scale=float(ref.abs().max());check.append(dict(layer=l,T=T,max_abs_diff=err,ref_max=scale))
                if err>tol*(1+scale):raise SystemExit(f'KV-step self-check failed at layer {l} T={T}: {err} vs ref max {scale}')
                k=max(1,chunk_rows//len(idx))
                for v0 in range(0,V,k):
                    vs=list(range(v0,min(V,v0+k)));R=len(vs)*len(idx)
                    x=X[vs][:,idx_t].reshape(R,S.d);fr=fro[vs].repeat_interleave(len(idx))
                    bv=dict(**{'in':vin.repeat(len(vs))},post=vpost.repeat(len(vs)))
                    y,_,_=S.step_last(x,Kb.repeat(len(vs),1,1),Vb.repeat(len(vs),1,1),T,fr,bv)
                    X[vs[0]:vs[-1]+1,idx_t]=y.view(len(vs),len(idx),S.d)
            log(f'  L{l0} group: layer {l} done {time.time()-t0:.0f}s')
        du=C['du'];M=torch.stack([S.margin(X[i],du,C['var_fin'] if fro[i] else None) for i in range(V)])
    return M,check
# ---------------------------------------------------------------- statistics
def boot_ci(x,blocks,B=2000,seed=0):
    rng=np.random.default_rng(seed);x=np.asarray(x);bl=np.asarray(blocks);ub=np.unique(bl);idx={b:np.where(bl==b)[0] for b in ub}
    s=[np.mean(np.concatenate([x[idx[b]] for b in rng.choice(ub,len(ub))])) for _ in range(B)];return [float(np.percentile(s,2.5)),float(np.percentile(s,97.5))]
def by_class(x,cls,blocks,ci=True):
    out={}
    for c in sorted(set(cls)):
        m=np.array(cls)==c;v=np.asarray(x)[m];out[c]=dict(mean=float(v.mean()),sd=float(v.std()),n=int(m.sum()))
        if ci:out[c]['ci95']=boot_ci(v,np.asarray(blocks)[m])
    return out
def direct_terms(S,C,ed):
    """(a) frozen direct term and direct_full for an edit list [(neuron, factor)] at layer l (cols from C['wcols'][l])."""
    l,cols=ed['layer'],C['wcols'][ed['layer']];A=C['act'][l];hf=C['hfin'];du=C['du']
    dv=sum(A[:,n][:,None]*f*cols[n][None] for n,f in ed['edit'])                       # removed vector (P,d)
    a=-((S.g*dv)*du).sum(-1)*torch.rsqrt(C['var_fin']+S.eps)
    dfull=S.margin(hf-dv,du)-C['margin_base']
    return a,dfull
# ---------------------------------------------------------------- main per model
def run_model(S,model,which,spec,rows,res,out_f,cache_f,chunk_rows,tol):
    cls=[r['cls'] for r in rows];blocks=[r['block'] for r in rows];pairs=spec['pairs']
    # groups: parent -> parents; child -> each copy; 'both' attached to the old copy when same layer
    groups=[]
    if which=='parent':
        for p in pairs:l,n=parse(p);groups.append(dict(label=p,layer=l,neuron=n,role='parent',parent=p,extra=[]))
    else:
        for p,(old,new) in pairs.items():
            lo,no=parse(old);ln,nn=parse(new)
            groups.append(dict(label=old,layer=lo,neuron=no,role='old',parent=p,extra=[('both',[(no,1.0),(nn,1.0)])] if lo==ln else []))
            groups.append(dict(label=new,layer=ln,neuron=nn,role='new',parent=p,extra=[]))
    tlayers=sorted({g['layer'] for g in groups});nt={l:sorted({g['neuron'] for g in groups if g['layer']==l}) for l in tlayers}
    for g in groups:
        for _,ed in g['extra']:
            for n,_ in ed:
                if n not in nt[g['layer']]:nt[g['layer']].append(n)
    C=base_pass(S,rows,tlayers,nt,spec,cache_f);cm={c:torch.tensor(np.array(cls)==c) for c in sorted(set(cls))}
    M=res['models'].setdefault(which,dict(model=model,which=which,n_prompts=len(rows),per_class={c:cls.count(c) for c in set(cls)},texts_sha256=sha([r['text'] for r in rows]),
        base=dict(margin=by_class(C['margin_base'].numpy(),cls,blocks,ci=False),rms_final=float(torch.sqrt(C['var_fin']).mean()),base_seconds=C['seconds']),groups={}))
    M['base']['margin_mean']=float(C['margin_base'].mean())
    for g in groups:
        if g['label'] in M['groups'] and M['groups'][g['label']].get('done'):log('skip done',g['label']);continue
        l,n=g['layer'],g['neuron'];ctrl=C['ctrl'][(l,n)];t0=time.time()
        variants=[('zero',[(n,1.0)],False),('zero_frozen',[(n,1.0)],True)]
        for lab,ed in g['extra']:variants+=[(lab,ed,False),(lab+'_frozen',ed,True)]
        for j in ctrl:variants+=[(f'ctrl|L{l}N{j}|zero',[(j,1.0)],False),(f'ctrl|L{l}N{j}|zero_frozen',[(j,1.0)],True)]
        log(f'group {g["label"]} ({g["role"]} of {g["parent"]}): {len(variants)} variants, layers {l+1}..{S.L-1}')
        Mg,check=run_group(S,C,rows,l,variants,chunk_rows,tol);mb=C['margin_base']
        A=C['act'][l];R=dict(layer=l,neuron=n,role=g['role'],parent=g['parent'],seconds=time.time()-t0,n_variants=len(variants),
            act=dict(by_class={c:dict(mean=float(A[:,n][m].mean()),frac_pos=float((A[:,n][m]>0).float().mean())) for c,m in cm.items()},abs_mean=float(A[:,n].abs().mean()),
                     abs_rank_in_layer=float((A.abs().mean(0)<A[:,n].abs().mean()).float().mean())),w_down_norm=float(C['wnorm'][l][n]),
            matched_controls=[dict(neuron=f'L{l}N{j}',abs_act=float(A[:,j].abs().mean()),w_down_norm=float(C['wnorm'][l][j]),act_by_class={c:float(A[:,j][m].mean()) for c,m in cm.items()}) for j in ctrl],
            kv_check=dict(max_abs_diff=max([c['max_abs_diff'] for c in check],default=0.0),max_rel=max([c['max_abs_diff']/(1+c['ref_max']) for c in check],default=0.0),n=len(check)),variants={},per_prompt={})
        lab2i={v[0]:i for i,v in enumerate(variants)}
        def decomp(base_lab,ed,store_pp):
            dfull=(Mg[lab2i[base_lab]]-mb).numpy();dfro=(Mg[lab2i[base_lab+'_frozen']]-mb).numpy()
            a,dd=direct_terms(S,C,dict(layer=l,edit=ed));a=a.numpy();dd=dd.numpy()
            q=dict(d_full=dfull,d_frozen_all=dfro,a_direct_frozen=a,direct_full=dd,b_final_denom=dd-a,c_rest=dfull-dd,c_comp_frozen=dfro-a,c_denom_all=dfull-dfro,c_denom_later=(dfull-dfro)-(dd-a))   # identities: d_full = a + c_comp + c_denom_all; c_denom_all = b + c_denom_later; c_rest = c_comp + c_denom_later
            out={k:by_class(v,cls,blocks,ci=store_pp) for k,v in q.items()}
            if store_pp:R['per_prompt'][base_lab]={k:[round(float(x),5) for x in v] for k,v in q.items()}
            return out
        R['variants']['zero']=decomp('zero',[(n,1.0)],True)
        for lab,ed in g['extra']:R['variants'][lab]=decomp(lab,ed,True)
        for j in ctrl:R['variants'][f'ctrl|L{l}N{j}']=decomp(f'ctrl|L{l}N{j}|zero',[(j,1.0)],False)
        # control summary per class: p95 of |mean| over controls for each quantity
        R['ctrl_summary']={k:{c:dict(abs_p95=float(np.percentile([abs(R['variants'][f'ctrl|L{l}N{j}'][k][c]['mean']) for j in ctrl],95)),
                                   abs_max=float(max(abs(R['variants'][f'ctrl|L{l}N{j}'][k][c]['mean']) for j in ctrl)),
                                   mean=float(np.mean([R['variants'][f'ctrl|L{l}N{j}'][k][c]['mean'] for j in ctrl])),
                                   sd=float(np.std([R['variants'][f'ctrl|L{l}N{j}'][k][c]['mean'] for j in ctrl]))) for c in sorted(set(cls))} for k in R['variants']['zero']}
        R['done']=True;M['groups'][g['label']]=R;res['updated']=time.strftime('%Y-%m-%d %H:%M:%S')
        tmp=out_f.with_suffix('.tmp');json.dump(res,open(tmp,'w'),indent=1);os.replace(tmp,out_f);update_doc(res)
        z=R['variants']['zero'];log(f'  done {g["label"]} {R["seconds"]:.0f}s',{c:{k:round(z[k][c]['mean'],3) for k in ('d_full','d_frozen_all','a_direct_frozen','direct_full')} for c in z['d_full']})
    return res
# ---------------------------------------------------------------- summary / doc
def table(res):
    """Rows: model, label, role, parent, class, act mean, d_full, d_frozen_all, a, b, c, ctrl p95 |a|, ctrl p95 |d_full|."""
    rows=[]
    for wh,M in res.get('models',{}).items():
        m=f"{M['model']}({wh})"
        for lab,R in M['groups'].items():
            for vlab,V in R['variants'].items():
                if vlab.startswith('ctrl|'):continue
                for c in V['d_full']:
                    rows.append(dict(model=m,label=lab if vlab=='zero' else f"{R['parent']}|both",role=R['role'] if vlab=='zero' else 'both',parent=R['parent'],cls=c,
                        act=R['act']['by_class'][c]['mean'] if vlab=='zero' else None,frac_pos=R['act']['by_class'][c]['frac_pos'] if vlab=='zero' else None,
                        d_full=V['d_full'][c]['mean'],d_full_ci=V['d_full'][c].get('ci95'),d_frozen_all=V['d_frozen_all'][c]['mean'],d_frozen_ci=V['d_frozen_all'][c].get('ci95'),
                        a=V['a_direct_frozen'][c]['mean'],a_ci=V['a_direct_frozen'][c].get('ci95'),b=V['b_final_denom'][c]['mean'],c_rest=V['c_rest'][c]['mean'],
                        c_comp=V['c_comp_frozen'][c]['mean'],c_denom=V['c_denom_all'][c]['mean'],
                        ctrl_a_p95=R['ctrl_summary']['a_direct_frozen'][c]['abs_p95'],ctrl_dfull_p95=R['ctrl_summary']['d_full'][c]['abs_p95'],ctrl_dfro_p95=R['ctrl_summary']['d_frozen_all'][c]['abs_p95'],
                        ctrl_denom_mean=R['ctrl_summary']['c_denom_all'][c]['mean'],ctrl_denom_p95=R['ctrl_summary']['c_denom_all'][c]['abs_p95']))
    return rows
def verdicts(res,spec):
    """Per copy and class: does the sign of the parent's effect reverse in d_full, and does the reversal survive with frozen
    denominators (d_frozen_all) and in the direct frozen term a? CI must exclude 0 for the copy's quantity."""
    out=[];P=res.get('models',{}).get('parent',{}).get('groups',{});Cm=res.get('models',{}).get('child',{}).get('groups',{})
    for p,copies in spec['pairs'].items():
        if p not in P:continue
        for lab in copies+[f'{p}|both']:
            R=Cm.get(copies[0]) if lab.endswith('|both') else Cm.get(lab);key='both' if lab.endswith('|both') else 'zero'
            if not R or key not in R['variants']:continue
            V=R['variants'][key];Pv=P[p]['variants']['zero']
            for c in V['d_full']:
                def sg(x,ci):return 0 if ci and ci[0]<0<ci[1] else int(np.sign(x))
                sp=sg(Pv['d_full'][c]['mean'],Pv['d_full'][c]['ci95']);sf=sg(V['d_full'][c]['mean'],V['d_full'][c]['ci95'])
                sfro=sg(V['d_frozen_all'][c]['mean'],V['d_frozen_all'][c]['ci95']);sa=sg(V['a_direct_frozen'][c]['mean'],V['a_direct_frozen'][c]['ci95']);spa=sg(Pv['a_direct_frozen'][c]['mean'],Pv['a_direct_frozen'][c]['ci95'])
                out.append(dict(parent=p,copy=lab,cls=c,parent_d_full=Pv['d_full'][c]['mean'],copy_d_full=V['d_full'][c]['mean'],copy_d_frozen_all=V['d_frozen_all'][c]['mean'],parent_a=Pv['a_direct_frozen'][c]['mean'],copy_a=V['a_direct_frozen'][c]['mean'],
                    reversed_full=bool(sp and sf and sp==-sf),reversed_frozen_all=bool(sp and sfro and sp==-sfro),reversed_direct_a=bool(spa and sa and spa==-sa),
                    copy_denom_share=float(V['c_denom_all'][c]['mean']/V['d_full'][c]['mean']) if abs(V['d_full'][c]['mean'])>1e-9 else None,
                    copy_a_above_ctrl=bool(abs(V['a_direct_frozen'][c]['mean'])>R['ctrl_summary']['a_direct_frozen'][c]['abs_p95']),copy_dfro_above_ctrl=bool(abs(V['d_frozen_all'][c]['mean'])>R['ctrl_summary']['d_frozen_all'][c]['abs_p95'])))
    return out
def update_doc(res):
    rows=table(res);spec=res.get('spec',{});vd=verdicts(res,spec) if spec else []
    L=['<!-- AUTO-START -->',f"_Automatyczna tabela postępu, aktualizacja {res.get('updated','')}; plik {res.get('out','')}. Δ = margines(pos−neg) po zerowaniu − baza, średnia per klasa; a = człon bezpośredni z zamrożonym mianownikiem końcowej normy; b = efekt mianownika końcowej normy na ścieżce bezpośredniej; c = reszta przez dalsze warstwy (c_comp: przy zamrożonych mianownikach, c_denom: wszystkie mianowniki); ctrl = p95 |średniej| z {spec.get('n_ctrl','?')} kontroli dopasowanych |akt| i ‖w_down‖._",'',
       '| model | neuron | rola | rodzic | klasa | akt | Δ_full [CI] | Δ_frozen_all [CI] | a [CI] | b | c (c_comp / c_denom) | ctrl p95: a / Δ_full / Δ_frozen |','|---|---|---|---|---|---|---|---|---|---|---|---|']
    f=lambda x:'—' if x is None else f'{x:+.3f}';ci=lambda c:'' if not c else f' [{c[0]:+.2f},{c[1]:+.2f}]'
    for r in rows:L.append(f"| {r['model']} | {r['label']} | {r['role']} | {r['parent']} | {r['cls']} | {f(r['act'])} | {f(r['d_full'])}{ci(r['d_full_ci'])} | {f(r['d_frozen_all'])}{ci(r['d_frozen_ci'])} | {f(r['a'])}{ci(r['a_ci'])} | {f(r['b'])} | {f(r['c_rest'])} ({f(r['c_comp'])} / {f(r['c_denom'])}) | {r['ctrl_a_p95']:.3f} / {r['ctrl_dfull_p95']:.3f} / {r['ctrl_dfro_p95']:.3f} |")
    if vd:
        L+=['','**Werdykty (kopia vs rodzic, znak liczony tylko gdy CI95 blokowe nie zawiera 0):**','','| rodzic | kopia | klasa | Δ_full rodzic → kopia | odwrócenie Δ_full | odwrócenie Δ_frozen_all | odwrócenie a (bezpośredni, zamrożony) | a rodzic → kopia | udział mianowników w Δ_full kopii | a kopii > ctrl p95 | Δ_frozen kopii > ctrl p95 |','|---|---|---|---|---|---|---|---|---|---|---|']
        for v in vd:
            share='—' if v['copy_denom_share'] is None else f"{100*v['copy_denom_share']:.0f}%";yn=lambda b:'TAK' if b else 'nie'
            L.append(f"| {v['parent']} | {v['copy']} | {v['cls']} | {v['parent_d_full']:+.3f} → {v['copy_d_full']:+.3f} | {yn(v['reversed_full'])} | {yn(v['reversed_frozen_all'])} ({v['copy_d_frozen_all']:+.3f}) | {yn(v['reversed_direct_a'])} | {v['parent_a']:+.3f} → {v['copy_a']:+.3f} | {share} | {yn(v['copy_a_above_ctrl']).lower()} | {yn(v['copy_dfro_above_ctrl']).lower()} |")
    L.append('<!-- AUTO-END -->');block='\n'.join(L)
    txt=DOC.read_text(encoding='utf-8') if DOC.exists() else f'# Dekompozycja Δ marginesu kopii zaimków 14B→32B (2026-11-08)\n\n<!-- AUTO-START -->\n<!-- AUTO-END -->\n'
    i=txt.find('<!-- AUTO-START -->');j=txt.find('<!-- AUTO-END -->')
    txt=txt[:i]+block+txt[j+len('<!-- AUTO-END -->'):] if i>=0 and j>=0 else txt+'\n'+block+'\n'
    DOC.write_text(txt,encoding='utf-8')
def summarize(out='decomp_pron'):
    res=json.load(open(OUT/f'{out}.json'));rows=table(res)
    for r in rows:print(r['model'],r['label'],r['role'],r['cls'],'act',None if r['act'] is None else round(r['act'],2),'d_full',round(r['d_full'],3),'d_frozen_all',round(r['d_frozen_all'],3),'a',round(r['a'],3),'b',round(r['b'],3),'c',round(r['c_rest'],3),'ctrl_a_p95',round(r['ctrl_a_p95'],3),'ctrl_dfull_p95',round(r['ctrl_dfull_p95'],3))
    for v in verdicts(res,res['spec']):print(json.dumps(v))
    update_doc(res);return res
def main():
    if len(sys.argv)>1 and sys.argv[1]=='summarize':return summarize(*sys.argv[2:])
    ap=argparse.ArgumentParser();ap.add_argument('spec');ap.add_argument('--which',default='parent,child');ap.add_argument('--threads',type=int,default=2);ap.add_argument('--out',default='decomp_pron')
    ap.add_argument('--tol',type=float,default=2e-3);ap.add_argument('--chunk_rows',type=int,default=None);ap.add_argument('--per_class',type=int,default=None)
    a=ap.parse_args();spec=json.load(open(a.spec));torch.set_num_threads(a.threads)
    try:import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    per_class=a.per_class or spec['per_class'];spec['_key']=sha(dict(pairs=spec['pairs'],task=spec['task'],per_class=per_class,n_ctrl=spec['n_ctrl'],seed=spec.get('seed',G.SEED)))
    out_f=OUT/f'{a.out}.json';res=json.load(open(out_f)) if out_f.exists() else {}
    if res.get('spec_key')!=spec['_key']:
        if res:log('existing output has a different spec key -> starting a new result file (old kept as .bak)');os.replace(out_f,out_f.with_suffix('.bak.json'))
        res=dict(out=str(out_f.relative_to(ROOT)),spec_key=spec['_key'],spec={k:v for k,v in spec.items() if not k.startswith('_')},spec_file=str(a.spec),per_class=per_class,threads=a.threads,tol=a.tol,started=time.strftime('%Y-%m-%d %H:%M:%S'),models={})
    for which in a.which.split(','):
        model=spec[which+'_model'];spec['_model']=model;log('=== model',model,which,'threads',a.threads)
        S=Stream(ROOT/'models'/model);sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
        rows=G.build_rows(sh,spec['task'],seed=spec.get('seed',G.SEED),per_class=per_class);assert len(rows)>=2*per_class*0.9,len(rows)
        chunk=a.chunk_rows or spec.get('chunk_rows',1200)
        run_model(S,model,which,spec,rows,res,out_f,OUT/f'{a.out}_cache_{which}_{model}.pt',chunk,a.tol);del S
    res['finished']=time.strftime('%Y-%m-%d %H:%M:%S');tmp=out_f.with_suffix('.tmp');json.dump(res,open(tmp,'w'),indent=1);os.replace(tmp,out_f);update_doc(res);log('done',out_f)
if __name__=='__main__':main()

"""A3 on a SECOND FAMILY (16.11): is the compensation/amplification ratio r inherited by depth copies Qwen3-14B -> Qwen3-32B?
Copy of atlas/heavy_A3_comp.py (Qwen2.5, result r=0.956 / layer-demeaned 0.967) with MINIMAL changes; prereg
docs/PREREG_A3_qwen3_2026-11-16.md (sha in docs/PREREG_A3_qwen3_2026-11-16.sha256). Changes vs the original:
  (1) models Qwen3-14B / Qwen3-32B; depth map from I3 prediction rule '0-7:0;8-31:0,24;32-39:24' (old copy = same index at l+24;
      all frozen parents are in 32-39 -> exactly one old copy). Twins (+17408, 'new' block) are NOT measured (same scope as Qwen2.5).
  (2) pairs = union of two FROZEN sources, no selection on any A3 outcome:
      a) HAMULCE_B2 selected_B2.json (12 parents, female/male -> pronoun_so), file sha checked, copy = B2 child unit block 'old';
      b) I3 prediction.json primary predictions (frozen 15.11 07:01, canonical sha 1d0bba7f..., file sha 25fe19a8...) whose task
         has a paper_gen counterpart: gender_noun_pronoun -> pronoun_so, sva_has -> sva. Others (tense, language, color, emotion)
         have no paper_gen task and are listed as 'excluded_no_task' (not measured).  Dedup on (parent, task).
  (3) Stream3 = decomp_pron.Stream for qwen3 (Qwen3DecoderLayer; q_norm/k_norm applied in step_last, also to the cached
      pre-norm K; strict key check on every layer load). decomp_pron.py itself is unchanged (sha frozen).
  (4) every model x task decomposition runs in its OWN SUBPROCESS (--stage); the orchestrator holds no model memory and waits for
      free RAM BEFORE each stage (known bug of heavy_*: RAM kept after a stage -> deadlock on wait_ram). Child has an RSS guard.
  (5) tests() moved to module level (identical code) so --selftest can exercise it; verdict mapped to
      SUPPORTED / NOT_SUPPORTED / UNDERPOWERED / UNTESTABLE (prereg thresholds, below).
Measurement, cells, inclusion |a|>=0.3 in both, T-corr (within-task pair-level null), T-layer (layer-demeaned, null within
task and copy layer +-1), T-equiv, secondary parent-only variant: identical to heavy_A3_comp.py (see its docstring).
Usage: python -m atlas.heavy_A3_comp_qwen3 --selftest     (no models, no RAM)
       SMOKE=1 python -m atlas.heavy_A3_comp_qwen3        (1 pair, 4 prompts/class, 1 control -> analysis/atlas/heavy_1110/A3_qwen3_smoke)
       python -m atlas.heavy_A3_comp_qwen3                 (full; -> analysis/atlas/heavy_1110/A3_qwen3)"""
import sys,os,json,hashlib,time,subprocess,gc
import numpy as np,torch
from atlas.heavy_common import *
from atlas import decomp_pron as DP
from atlas import paper_gen as G
DP.update_doc=lambda res:None     # never touch docs/DEKOMPOZYCJA_32B
PRED=ROOT/'analysis'/'atlas'/'heavy_1110'/'I_qwen3'/'prediction.json'
PRED_FILE_SHA='25fe19a8692fc708a0c32ea1cd44948bcc34bdbcd947ee08a4197cb2225c36b5'
PRED_CANON_SHA='1d0bba7f7ea84aa5530885c22cfdd238317d5839869f80d02a7024fdeca0ad11'
B2F=ROOT/'analysis'/'atlas'/'heavy_1110'/'HAMULCE_B2'/'selected_B2.json'
B2_FILE_SHA='1a7768f4dc6c3e4721fbb9b6c4d6ada805e9a58324834a8fd48b652f2a0e891c'
B2_SELECTED_SHA='9ea992e0492db0c30d3c0037101833f236bdfce6810bf6bc6c8c511477f1b5fa'
PARENT,CHILD='Qwen3-14B','Qwen3-32B';SHIFT=24;COPY_RANGE=(32,39)
TASK={'female':'pronoun_so','male':'pronoun_so','pronoun_so':'pronoun_so','plural_verb':'sva','singular_verb':'sva','attractor':'sva','sva_was':'sva',
      'yes':'yesno','no':'yesno','yesno':'yesno','capital':'capital','blank':'blank','reflexive':'reflexive'}
I3TASK={'gender_noun_pronoun':'pronoun_so','sva_has':'sva'}        # I3 held-out task -> paper_gen task (prereg P2)
PER=60 if not SMOKE else 4;NCTRL=6 if not SMOKE else 1;NP=10000 if not SMOKE else 200
RAM_NEED={PARENT:5.0,CHILD:7.0};RSS_MAX_GB=10.0                    # free GB before a stage; hard RSS cap inside a stage
# ---------------------------------------------------------------- Qwen3 stream (one decoder layer in memory)
from transformers.models.qwen3 import modeling_qwen3 as Q3
class Stream3(DP.Stream):
    """decomp_pron.Stream for qwen3: Qwen3DecoderLayer, per-head q_norm/k_norm (also on the cached pre-norm base K),
    o_proj in = nh*hd (32B: 8192 != d 5120). cfg/W injectable for the model-free selftest."""
    def __init__(s,path=None,cfg=None,W=None):
        from transformers import AutoConfig
        from atlas.stream_redundancy import Weights
        s.cfg=cfg or AutoConfig.from_pretrained(path);s.cfg._attn_implementation='sdpa';assert s.cfg.model_type=='qwen3',s.cfg.model_type
        assert not getattr(s.cfg,'use_sliding_window',False),'sliding window not supported'
        s.W=W if W is not None else (Weights(path) if path else None)
        s.layer=Q3.Qwen3DecoderLayer(s.cfg,0).eval();s.rot=Q3.Qwen3RotaryEmbedding(s.cfg);s.eps=s.cfg.rms_norm_eps
        if s.W is not None:
            s.g=s.W.get('model.norm.weight');s.hkey='lm_head.weight' if 'lm_head.weight' in s.W.keys else 'model.embed_tokens.weight'
        s.L=s.cfg.num_hidden_layers;s.ff=s.cfg.intermediate_size;s.d=s.cfg.hidden_size;s.nh=s.cfg.num_attention_heads;s.nkv=s.cfg.num_key_value_heads
        s.hd=s.layer.self_attn.head_dim;s.scaling=s.layer.self_attn.scaling;s.cur=-1;s.want=False;s.cap=None;s.wantkv=False;s.kv=None;s.cs={}
        s.layer.mlp.down_proj.register_forward_pre_hook(s._down);s.layer.self_attn.k_proj.register_forward_hook(s._k);s.layer.self_attn.v_proj.register_forward_hook(s._v)
        s.names=[k for k in s.layer.state_dict()]
    def load(s,l):
        """Strict: every module tensor must exist in the checkpoint and no checkpoint tensor of the layer may be left out."""
        sd=s.layer.state_dict();p=f'model.layers.{l}.';ck={k[len(p):] for k in s.W.keys if k.startswith(p)}
        assert ck==set(s.names),('qwen3 layer key mismatch',l,sorted(ck^set(s.names)))
        for k in s.names:t=s.W.get(p+k);sd[k].copy_(t);del t
        s.cur=l
    def step_last(s,x,Kb,Vb,T,frozen=None,bvar=None):
        L=s.layer;A=L.self_attn;R=x.shape[0];c,si=s.cossin(T);F=torch.nn.functional
        h,var_in=s.rms(x,L.input_layernorm.weight,frozen,None if bvar is None else bvar['in'])
        q=A.q_norm(F.linear(h,A.q_proj.weight,A.q_proj.bias).view(R,s.nh,s.hd)).view(R,s.nkv,s.nh//s.nkv,s.hd)
        k=A.k_norm(F.linear(h,A.k_proj.weight,A.k_proj.bias).view(R,s.nkv,s.hd));v=F.linear(h,A.v_proj.weight,A.v_proj.bias).view(R,s.nkv,s.hd)
        cl,sl=c[T-1],si[T-1];q=q*cl+s.rh(q)*sl;k=k*cl+s.rh(k)*sl
        Kb=A.k_norm(Kb.view(R,T-1,s.nkv,s.hd));Kr=Kb*c[:T-1,None]+s.rh(Kb)*si[:T-1,None]
        K=torch.cat([Kr,k[:,None]],1);V=torch.cat([Vb.view(R,T-1,s.nkv,s.hd),v[:,None]],1)
        sc=torch.einsum('rgkd,rtgd->rgkt',q,K)*s.scaling;p=torch.softmax(sc,-1)
        o=torch.einsum('rgkt,rtgd->rgkd',p,V).reshape(R,s.nh*s.hd);x=x+F.linear(o,A.o_proj.weight)
        h2,var_post=s.rms(x,L.post_attention_layernorm.weight,frozen,None if bvar is None else bvar['post'])
        m=L.mlp.down_proj(L.mlp.act_fn(L.mlp.gate_proj(h2))*L.mlp.up_proj(h2))
        return x+m,var_in,var_post
# ---------------------------------------------------------------- frozen pairs
def canon_sha(o):return hashlib.sha256(json.dumps(o,sort_keys=True).encode()).hexdigest()
def frozen_pairs():
    raw=PRED.read_bytes();assert hashlib.sha256(raw).hexdigest()==PRED_FILE_SHA,'I3 prediction.json changed'
    P=json.loads(raw);s=P.pop('sha256');assert s==PRED_CANON_SHA and canon_sha(P)==s,'I3 prediction canonical sha mismatch'
    raw=B2F.read_bytes();assert hashlib.sha256(raw).hexdigest()==B2_FILE_SHA,'selected_B2.json changed';B=json.loads(raw)
    assert B['selected_sha256']==B2_SELECTED_SHA
    def chk(par,cp):
        l,n=DP.parse(par);cl,cn=DP.parse(cp);assert COPY_RANGE[0]<=l<=COPY_RANGE[1] and cl==l+SHIFT and cn==n,(par,cp);return cp
    pairs=[];seen=set();excl=[]
    old={u['parent'].split('|')[1]:u['name'] for u in B['child_units'] if u.get('block')=='old' and u.get('role')=='copy'}
    for u in B['selected']:
        p=dict(parent=u['name'],copy=chk(u['name'],old[u['name']]),concept=u['pref'],source='B2');pairs.append(p);seen.add((p['parent'],TASK[p['concept']]))
    for q in P['predictions']:
        if not q['primary'] or q['slot']!='old':continue
        t=I3TASK.get(q['task'])
        if t is None:excl.append(dict(parent=q['parent'],task=q['task']));continue
        if (q['parent'],t) in seen:continue
        seen.add((q['parent'],t));pairs.append(dict(parent=q['parent'],copy=chk(q['parent'],q['child']),concept={'pronoun_so':'pronoun_so','sva':'sva_was'}[t],source='I3:'+q['task']))
    # sva_was maps to task sva in TASK (same as the Qwen2.5 script); concept label only selects the task
    return pairs,excl,dict(pred_file=PRED_FILE_SHA,pred_canon=PRED_CANON_SHA,b2_file=B2_FILE_SHA,b2_selected=B2_SELECTED_SHA)
# ---------------------------------------------------------------- RAM helpers
def free_gb():
    import psutil;return psutil.virtual_memory().available/2**30
def wait_ram(gb,tag):
    said=0
    while free_gb()<gb:
        if time.time()-said>1800:log(f'WAIT RAM {tag}: free={free_gb():.1f} need={gb}');said=time.time()
        time.sleep(60)
    log(f'RAM ok {tag}: free={free_gb():.1f} GB need={gb}')
def rss_guard():
    import threading,psutil
    def run():
        pr=psutil.Process()
        while True:
            if pr.memory_info().rss/2**30>RSS_MAX_GB:log(f'RSS GUARD: {pr.memory_info().rss/2**30:.1f} GB > {RSS_MAX_GB} -> abort (checkpoint per group kept)');os._exit(3)
            time.sleep(5)
    threading.Thread(target=run,daemon=True).start()
# ---------------------------------------------------------------- one stage (child process)
def spec_for(task,ps,key):
    spec=dict(task=task,per_class=PER,n_ctrl=NCTRL,seed=11,pairs=sorted({p[key] for p in ps}))
    spec['_key']=DP.sha(dict(pairs=spec['pairs'],task=task,per_class=PER,n_ctrl=NCTRL,seed=11));return spec
def stage(key,task):
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    below_normal();torch.set_num_threads(3);rss_guard();O=outdir('A3_qwen3')
    model=PARENT if key=='parent' else CHILD;pairs=select(frozen_pairs()[0]);ps=[p for p in pairs if TASK[p['concept']]==task]
    spec=spec_for(task,ps,key);spec['_model']=model
    out_f=O/f'decomp_{key}_{task}.json';res=load(out_f,None) or {}
    if res.get('spec_key')!=spec['_key']:res=dict(spec_key=spec['_key'],spec={k:v for k,v in spec.items() if not k.startswith('_')},models={})
    S=Stream3(ROOT/'models'/model);shim=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
    rows=G.build_rows(shim,task,seed=11,per_class=PER);log(f'{model}|{task}','rows',len(rows),'neurons',len(spec['pairs']))
    DP.run_model(S,model,'parent',spec,rows,res,out_f,O/f'cache_{key}_{task}_{model}.pt',1200,2e-3)
    (O/f'cache_{key}_{task}_{model}.pt').unlink(missing_ok=True)
    save(O/f'stage_{key}_{task}.done.json',dict(model=model,task=task,spec_key=spec['_key'],t=time.strftime('%Y-%m-%d %H:%M:%S')))
def select(pairs):
    return [p for p in pairs if p['source']=='B2'][:1] if SMOKE else pairs
# ---------------------------------------------------------------- tests (identical to heavy_A3_comp.tests, module level)
def tests(inc,tag,cells_total,NP=NP):
    from scipy.stats import pearsonr,spearmanr
    rp=np.array([x['r_parent'] for x in inc]);rc=np.array([x['r_copy'] for x in inc]);obs=float(pearsonr(rp,rc)[0]);obs_s=float(spearmanr(rp,rc)[0])
    rng=np.random.default_rng(20261109);null=[];nfb=0
    where={(x['task'],x['pair'],x['cls']):i for i,x in enumerate(inc)};strat={};tp={}
    for i,x in enumerate(inc):
        strat.setdefault((x['task'],x['cls']),[]).append(i);L=tp.setdefault(x['task'],[])
        if x['pair'] not in L:L.append(x['pair'])
    for _ in range(NP):
        pm={t:dict(zip(ps,rng.permutation(ps))) for t,ps in tp.items()};perm=[]
        for i,x in enumerate(inc):
            j=where.get((x['task'],pm[x['task']][x['pair']],x['cls']))
            if j is None:j=int(rng.choice(strat[(x['task'],x['cls'])]));nfb+=1
            perm.append(j)
        null.append(pearsonr(rp,rc[perm])[0] if np.std(rc[perm])>0 else 0.0)
    null=np.nan_to_num(np.array(null));p=float((np.sum(null>=obs)+1)/(len(null)+1))
    diff=np.abs(rc-rp);share=float(np.mean(diff<=0.10))
    units=sorted({x['pair'] for x in inc});ix={u:[i for i,x in enumerate(inc) if x['pair']==u] for u in units};bs=[];bc=[]
    for _ in range(2000):
        ii=np.concatenate([ix[u] for u in rng.choice(units,len(units))]);bs.append(np.median(diff[ii]))
        if len(set(ii))>2 and np.std(rp[ii])>0 and np.std(rc[ii])>0:bc.append(pearsonr(rp[ii],rc[ii])[0])
    ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
    se=[v for x in inc for v in (x['se_r_parent'],x['se_r_copy']) if v is not None];mse=float(np.median(se)) if se else None
    inh_task=bool(p<0.05 and obs>np.percentile(null,95))
    lay=np.array([x['layer'] for x in inc]);rpd=rp.copy();rcd=rc.copy()
    for L_ in np.unique(lay):mk=lay==L_;rpd[mk]-=rp[mk].mean();rcd[mk]-=rc[mk].mean()
    obs_l=float(pearsonr(rpd,rcd)[0]) if np.std(rpd)>0 and np.std(rcd)>0 else 0.0
    play={x['pair']:x['layer'] for x in inc};ptask={x['pair']:x['task'] for x in inc}
    cand={u:[v for v in play if v!=u and ptask[v]==ptask[u] and abs(play[v]-play[u])<=1] for u in play}
    stratL={}
    for i,x in enumerate(inc):stratL.setdefault((x['task'],x['cls']),[]).append(i)
    nl_d=[];nl_raw=[];nopart=0;nfb_l=0
    for _ in range(NP):
        pm={u:(cand[u][int(rng.integers(len(cand[u])))] if cand[u] else u) for u in play};perm=[]
        for i,x in enumerate(inc):
            if not cand[x['pair']]:nopart+=1
            j=where.get((x['task'],pm[x['pair']],x['cls']))
            if j is None:
                pool=[k for k in stratL[(x['task'],x['cls'])] if abs(inc[k]['layer']-x['layer'])<=1] or stratL[(x['task'],x['cls'])];j=int(rng.choice(pool));nfb_l+=1
            perm.append(j)
        nl_d.append(pearsonr(rpd,rcd[perm])[0] if np.std(rcd[perm])>0 and np.std(rpd)>0 else 0.0)
        nl_raw.append(pearsonr(rp,rc[perm])[0] if np.std(rc[perm])>0 else 0.0)
    nl_d=np.nan_to_num(np.array(nl_d));nl_raw=np.nan_to_num(np.array(nl_raw))
    p_l=float((np.sum(nl_d>=obs_l)+1)/(len(nl_d)+1));inh_layer=bool(p_l<0.05 and obs_l>np.percentile(nl_d,95))
    p_raw_l=float((np.sum(nl_raw>=obs)+1)/(len(nl_raw)+1))
    inh=bool(inh_task and inh_layer)
    eq='YES' if ci[1]<=0.10 else ('NO' if ci[0]>0.10 and mse is not None and mse<=0.05 else 'INCONCLUSIVE')
    sec=float(np.std(bc)) if bc else None
    T=dict(n=len(inc),n_pairs=len(units),pearson=obs,spearman=obs_s,pearson_se_pair_bootstrap=sec,null_mean=float(null.mean()),null_p95=float(np.percentile(null,95)),p=p,
        null_fallback_share=nfb/(NP*len(inc)),equiv_share_within_10pp=share,median_absdiff=float(np.median(diff)),median_absdiff_ci95_pair_bootstrap=ci,
        median_se_r_entity_bootstrap=mse,inherited='SUPPORTED' if inh else 'NOT supported',equivalence=eq,
        within_task_null_pass=inh_task,layer_test=dict(pearson_layer_demeaned=obs_l,null_mean=float(nl_d.mean()),null_p95=float(np.percentile(nl_d,95)),p=p_l,passes=inh_layer,
            raw_corr_under_layer_null_p=p_raw_l,raw_layer_null_p95=float(np.percentile(nl_raw,95)),no_partner_share=nopart/(NP*len(inc)),fallback_share=nfb_l/(NP*len(inc)),n_layers=int(len(np.unique(lay)))))
    T['text']=(f"[{tag}] corr(r_parent,r_copy)={obs:.2f} (SE {sec if sec is None else round(sec,2)}) vs null p95 {T['null_p95']:.2f}, p={p:.4f} (within-task null pass={inh_task}); layer-demeaned corr {obs_l:.2f} vs layer+-1 null p95 {T['layer_test']['null_p95']:.2f}, p={p_l:.4f} (pass={inh_layer}) -> inherited ratio {T['inherited']} (needs both); "
               f"equivalence +-10pp {eq} (median |diff| {np.median(diff):.3f} CI {ci[0]:.3f}-{ci[1]:.3f}, median SE r {mse if mse is None else round(mse,3)}); cells {len(inc)}/{cells_total}, pairs {len(units)}")
    return T
# ---------------------------------------------------------------- prereg verdict (P5 of the prereg)
MIN_CELLS,MIN_PAIRS,MAX_NOPARTNER=10,6,0.5
def verdict(T,n_inc):
    if T is None or n_inc<MIN_CELLS:return 'UNDERPOWERED'
    if T['n_pairs']<MIN_PAIRS or T['layer_test']['no_partner_share']>MAX_NOPARTNER:return 'UNDERPOWERED'
    return 'SUPPORTED' if (T['within_task_null_pass'] and T['layer_test']['passes']) else 'NOT_SUPPORTED'
# ---------------------------------------------------------------- orchestrator
def main():
    below_normal();O=outdir('A3_qwen3');R=load(O/'result.json',None) or dict(item='A3_qwen3',runs={})
    if R.get('verdict'):log('done');return
    allp,excl,shas=frozen_pairs();pairs=select(allp);R.update(frozen_sha256=shas,pairs=pairs,excluded_no_task=excl,smoke=SMOKE)
    try:R['script_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:pass
    bytask={}
    for p in pairs:bytask.setdefault(TASK[p['concept']],[]).append(p)
    save(O/'result.json',R)
    for key,model in (('parent',PARENT),('copy',CHILD)):
        for task in sorted(bytask):
            rk=f'{model}|{task}';done=load(O/f'stage_{key}_{task}.done.json',None)
            if done and done.get('spec_key')==spec_for(task,bytask[task],key)['_key']:R['runs'][rk]='done';continue
            gc.collect();wait_ram(RAM_NEED[model],rk);t0=time.time()
            rc=subprocess.run([sys.executable,'-m','atlas.heavy_A3_comp_qwen3','--stage',key,task],cwd=str(ROOT),env=dict(os.environ)).returncode
            if rc!=0:R['runs'][rk]=f'failed rc={rc}';save(O/'result.json',R);raise SystemExit(f'stage {rk} failed rc={rc} (rerun resumes; KV self-check failure = UNTESTABLE per prereg S2)')
            R['runs'][rk]='done';R.setdefault('stage_seconds',{})[rk]=time.time()-t0;save(O/'result.json',R)
    if SMOKE:
        R['smoke_check']=smoke_check(O,bytask);save(O/'result.json',R);log('SMOKE check',R['smoke_check']['passed'],R['smoke_check']['failures'])
        if not R['smoke_check']['passed']:raise SystemExit(4)
    analyse(O,R,pairs,bytask)
def analyse(O,R,pairs,bytask):
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    lab={}
    for key,model in (('parent',PARENT),('copy',CHILD)):
        shim=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
        for t in bytask:
            rows=G.build_rows(shim,t,seed=11,per_class=PER);Mx=load(O/f'decomp_{key}_{t}.json')['models']['parent']
            assert DP.sha([r['text'] for r in rows])==Mx['texts_sha256'],('rows differ from decomp',key,t)
            lab[(key,t)]=(np.array([r['cls'] for r in rows]),np.array([r['block'] for r in rows]))
    brng=np.random.default_rng(1011)
    def r_se(g,key,t,c,B=300):
        cl,bl=lab[(key,t)];m=cl==c;d=np.array(g['per_prompt']['zero']['d_full'])[m];a=np.array(g['per_prompt']['zero']['a_direct_frozen'])[m];b=bl[m]
        ub=np.unique(b);ix={u:np.where(b==u)[0] for u in ub};s=[]
        for _ in range(B):
            ii=np.concatenate([ix[u] for u in brng.choice(ub,len(ub))]);aa=a[ii].mean()
            if aa!=0:s.append(1-d[ii].mean()/aa)
        return float(np.std(s)) if len(s)>2 else None
    cells=[]
    for p in pairs:
        t=TASK[p['concept']];Pg=load(O/f'decomp_parent_{t}.json')['models']['parent']['groups'].get(p['parent']);Cg=load(O/f'decomp_copy_{t}.json')['models']['parent']['groups'].get(p['copy'])
        if not Pg or not Cg:continue
        for c in Pg['variants']['zero']['d_full']:
            ap=Pg['variants']['zero']['a_direct_frozen'][c]['mean'];ac=Cg['variants']['zero']['a_direct_frozen'][c]['mean']
            dp_=Pg['variants']['zero']['d_full'][c]['mean'];dc=Cg['variants']['zero']['d_full'][c]['mean']
            cells.append(dict(pair=p['parent'],copy=p['copy'],concept=p['concept'],source=p['source'],task=t,cls=c,layer=int(p['copy'][1:].split('N')[0]),a_parent=ap,a_copy=ac,
                d_parent=dp_,d_copy=dc,r_parent=1-dp_/ap if ap else None,r_copy=1-dc/ac if ac else None,
                se_r_parent=r_se(Pg,'parent',t,c),se_r_copy=r_se(Cg,'copy',t,c),
                included=bool(abs(ap)>=0.3 and abs(ac)>=0.3),included_parent_only=bool(abs(ap)>=0.3 and ac)))
    R['cells']=cells;R['n_cells']=len(cells)
    inc=[x for x in cells if x['included']];inc2=[x for x in cells if x['included_parent_only']];R['n_included']=len(inc);R['n_included_parent_only']=len(inc2)
    R['tests']=tests(inc,'both |a|>=0.3 (primary)',len(cells)) if len(inc)>=5 else None
    R['tests_parent_only']=tests(inc2,'|a_parent|>=0.3 only (secondary)',len(cells)) if len(inc2)>=5 else None
    R['tests_B2_only']=(lambda s:tests(s,'B2 source only (sensitivity)',len(cells)) if len(s)>=5 else None)([x for x in inc if x['source']=='B2'])
    R['prereg_verdict']=verdict(R['tests'],len(inc));R['prereg_verdict_parent_only']=verdict(R['tests_parent_only'],len(inc2))
    R['verdict']=f"PREREG {R['prereg_verdict']} || "+(R['tests']['text'] if R['tests'] else f'too few cells with |a|>=0.3 ({len(inc)})')+(' || '+R['tests_parent_only']['text'] if R['tests_parent_only'] else '')
    R['tests_no_last_layer']=(lambda s:tests(s,'without L63 cells (descriptive, ANEKS1 H2)',len(cells)) if len(s)>=5 else None)([x for x in inc if x['layer']!=CHILD_LAST])
    if SMOKE:R['verdict']='SMOKE (not a result) || '+R['verdict']
    save(O/'result.json',R);log(R['verdict'])
# ---------------------------------------------------------------- ANEKS1 HIGH-1: SMOKE acceptance (structure only, no A3 numbers)
CHILD_LAST=63;KV_REL_MAX=1e-4
def smoke_check(O,bytask):
    """kv_check.max_rel (= max |diff|/(1+ref_max), only layers AFTER the target) < 1e-4 for every group with >=1 checked layer,
    >=1 checked group per model x task, and base margin mean > 0 for EVERY class in both models. Fails -> SystemExit(4)."""
    rep={};bad=[]
    for key in ('parent','copy'):
        for t in bytask:
            M=load(O/f'decomp_{key}_{t}.json')['models']['parent'];g=M['groups'];kv={k:v['kv_check'] for k,v in g.items()}
            chk=[v for v in kv.values() if v['n']>0];mr=max([v['max_rel'] for v in chk],default=None);mg={c:v['mean'] for c,v in M['base']['margin'].items()}
            rep[f'{key}|{t}']=dict(kv=kv,max_rel=mr,base_margin=mg,classes=sorted(mg))
            if not chk:bad.append(f'{key}|{t}: no group with checked layers')
            elif mr>=KV_REL_MAX:bad.append(f'{key}|{t}: kv max_rel {mr:.2e} >= {KV_REL_MAX}')
            if len(mg)<2:bad.append(f'{key}|{t}: only classes {sorted(mg)}')
            for c,v in mg.items():
                if not v>0:bad.append(f'{key}|{t}: base margin class {c} = {v:.3f} not > 0')
    return dict(passed=not bad,failures=bad,detail=rep)
# ---------------------------------------------------------------- selftest (no models)
def selftest():
    torch.manual_seed(0);ok={}
    # (a) Stream3.step_last == HF Qwen3DecoderLayer on the last token (random tiny config, GQA, nh*hd != d)
    from transformers import Qwen3Config
    cfg=Qwen3Config(hidden_size=64,intermediate_size=96,num_attention_heads=8,num_key_value_heads=2,head_dim=16,num_hidden_layers=2,vocab_size=50,rms_norm_eps=1e-6)
    S=Stream3(cfg=cfg,W=None)
    with torch.no_grad():
        for n,t in S.layer.named_parameters():t.copy_(torch.randn_like(t)*(0.3 if 'norm' not in n else 1.0)+(1.0 if 'norm' in n else 0.0))
    x=torch.randn(3,7,64);S.wantkv=True;S.kv=[None,None]
    with torch.inference_mode():
        ref=S.step_full(x)[:,-1];Kb,Vb=S.kv;S.wantkv=False;y,_,_=S.step_last(x[:,-1],Kb,Vb,7)
    ok['step_last_maxdiff']=float((y-ref).abs().max());assert ok['step_last_maxdiff']<1e-4,ok
    with torch.inference_mode():   # the norm matters: without k_norm/q_norm the result must differ (guards against a no-op)
        A=S.layer.self_attn;w=(A.q_norm.weight.clone(),A.k_norm.weight.clone());A.q_norm.weight.mul_(3.0);y2,_,_=S.step_last(x[:,-1],Kb,Vb,7);A.q_norm.weight.copy_(w[0])
    ok['q_norm_sensitivity']=float((y2-ref).abs().max());assert ok['q_norm_sensitivity']>1e-3,ok
    with torch.inference_mode():   # ANEKS1 LOW-1: k_norm on the CACHED K matters too
        A.k_norm.weight.mul_(3.0);y3,_,_=S.step_last(x[:,-1],Kb,Vb,7);ref3=None;A.k_norm.weight.copy_(w[1])
    ok['k_norm_sensitivity']=float((y3-ref).abs().max());assert ok['k_norm_sensitivity']>1e-3,ok
    # (b) frozen pairs
    allp,excl,shas=frozen_pairs();ok['n_pairs']=len(allp);ok['by_source']={s:sum(p['source']==s for p in allp) for s in sorted({p['source'] for p in allp})}
    ok['by_task']={t:sum(TASK[p['concept']]==t for p in allp) for t in sorted({TASK[p['concept']] for p in allp})};ok['excluded_no_task']=len(excl)
    ok['layers_parent']=sorted({DP.parse(p['parent'])[0] for p in allp})
    # (c) tests/verdict on synthetic cells
    rng=np.random.default_rng(5)
    def syn(n_pairs,rho):
        out=[]
        for i in range(n_pairs):
            for c in ('female','male'):
                z=rng.normal();rp=0.3*z;rc=0.3*(rho*z+np.sqrt(1-rho**2)*rng.normal())
                out.append(dict(pair=f'L{34+i%6}N{i}',task='pronoun_so',cls=c,layer=58+i%6,r_parent=rp,r_copy=rc,se_r_parent=0.01,se_r_copy=0.01))
        return out
    a=syn(14,0.97);b=syn(14,0.0);c=syn(3,0.97)
    ok['syn_inherited']=verdict(tests(a,'syn',len(a),NP=500),len(a));ok['syn_null']=verdict(tests(b,'syn',len(b),NP=500),len(b));ok['syn_small']=verdict(tests(c,'syn',len(c),NP=200),len(c))
    assert ok['syn_inherited']=='SUPPORTED' and ok['syn_null']=='NOT_SUPPORTED' and ok['syn_small']=='UNDERPOWERED',ok
    print(json.dumps(dict(selftest='PASS',**ok),indent=1));return ok
if __name__=='__main__':
    if '--selftest' in sys.argv:selftest()
    elif '--stage' in sys.argv:i=sys.argv.index('--stage');stage(sys.argv[i+1],sys.argv[i+2])
    else:main()

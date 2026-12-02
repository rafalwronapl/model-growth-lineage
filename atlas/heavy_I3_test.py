"""TEST I3 (replication on Qwen3-14B -> Qwen3-32B; generated from frozen heavy_I_test.py, see heavy_I3_common).
Original docstring (read Qwen3 for Qwen2.5, I_qwen3 for I, I3_REVIEW_RESOLVED for I_REVIEW_RESOLVED):
Test I, stage TEST: independent Qwen2.5-32B atlas on the held-out tasks + ablation of the FROZEN predictions and controls.

Refuses to start when: prediction.json is missing; its sha256 (canonical JSON without 'sha256') differs from the stored field or from
prediction.sha256; smoke flags of prediction and run differ; heavy_I_common.py / stream_atlas.py / tasks.py differ from the hashes
frozen in prediction.json (row selection must be identical); the rebuilt row digest differs; a FULL run without
analysis/audyt_20261110_claude/I_REVIEW_RESOLVED (independent pre-run review resolved).
Step A (independent of the prediction: the code path never reads it): atlas.stream_atlas.main on the child model, same held-out rows,
 K=4, 5 controls (identical to the 14B atlas of the prediction stage) -> <child>_atlasI.json. Recall + DLA-screen baseline.
Step B: one streamed ablation pass on TEST rows: primary predictions, twin/unconfirmed secondaries, frozen matched / position /
 random controls (step-A screen candidates are judged by step A itself). Per-row margin changes are stored. Checkpoint every 4 layers (partial.pt) and
 after each step (Ckpt). Criteria: prediction.json['criteria'] (frozen before the run), evaluated by evaluate().
lowprio BELOW_NORMAL, 2 threads. Smoke: SMOKE=1 TODO_SMOKE=8 (I_SMOKE_SMALL=1: Qwen2.5-0.5B, code path only).
Output: analysis/atlas/heavy_1110/I/result.json (verdict) + I/RESULT.md.
"""
import sys,os,re,json,time
from pathlib import Path
import numpy as np,torch
from atlas.heavy_common import ROOT,SMOKE,save,load,log
from atlas import heavy_I3_common as IC
from atlas import stream_atlas_q3 as SQ3
from atlas.todo_common import Ckpt
REVIEW=ROOT/'analysis'/'audyt_20261110_claude'/'I3_REVIEW_RESOLVED'
def NL(nm):l,n=map(int,re.match(r'L(\d+)N(\d+)$',nm).groups());return l,n
def load_prediction():
    if not IC.PRED_F.exists():raise SystemExit(f'REFUSE: {IC.PRED_F} missing (run atlas.heavy_I_predict first)')
    P=load(IC.PRED_F);s=P.pop('sha256',None)
    if s is None or IC.sha_obj(P)!=s:raise SystemExit('REFUSE: prediction.json sha256 mismatch (changed after freezing)')
    sf=IC.O/'prediction.sha256'
    if not sf.exists() or sf.read_text().strip()!=s:raise SystemExit('REFUSE: prediction.sha256 missing or different')
    if bool(P['smoke'])!=bool(SMOKE) or bool(P['small'])!=IC.SMALL:raise SystemExit('REFUSE: smoke/small flags differ from the prediction')
    for f in ('heavy_I3_common.py','stream_atlas.py','stream_atlas_q3.py','tasks.py','stream_redundancy.py','heavy_I3_test.py'):
        if IC.sha_file(ROOT/'atlas'/f)!=P['code'][f]:raise SystemExit(f'REFUSE: atlas/{f} changed since the prediction was frozen')
    return P,s
def ablate(S,test,V,CK,sig,chunk_rows=96,ck_every=4):
    """streamed zero-ablation (last token, down_proj input) of every variant in V=[(task,label,{l:[n]})] on TEST rows.
    Returns {(task,label): np.array of per-row margins (row order of `test` restricted to task)} incl. 'base'."""
    L0=min(l for _,_,z in V for l in z);tg={};log('ablation start layer L0',L0,'(review M6: low L0 multiplies runtime)')
    for i,r in enumerate(test):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    H={g:S.emb(torch.tensor([test[i]['ids'] for i in idx])) for g,idx in tg.items()};VS={};l2=0
    if CK.exists():
        try:
            st=torch.load(CK,weights_only=False)
            if st.get('sig')==sig:H,VS,l2=st['H'],st['VS'],st['l']+1;log('resume ablation after layer',st['l'])
            else:log('partial signature mismatch -> start over')
        except Exception as e:log('partial unreadable -> start over',repr(e))
    def ck(l):tmp=CK.with_suffix('.tmp');torch.save(dict(H=H,VS=VS,l=l,sig=sig),tmp);os.replace(tmp,CK)
    t0=time.time()
    with torch.inference_mode():
        for l in range(l2,S.L):
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l
            for g,idx in tg.items():
                x=H[g]
                if l==L0:VS[g]=[vi for vi,(t,_,_) in enumerate(V) if t==g[0]];x=torch.cat([x]*(1+len(VS[g])),0)
                P=len(idx);Z=[((j+1),V[vi][2]) for j,vi in enumerate(VS[g])] if l>=L0 else []
                nb=x.shape[0]//P;CB=max(1,int(chunk_rows//max(P,1)));outs=[]
                for a in range(0,nb,CB):
                    S.zero=[(slice((j-a)*P,(j-a+1)*P),z) for j,z in Z if a<=j<a+CB];outs.append(S.step(x[a*P:min(nb,a+CB)*P]))
                H[g]=torch.cat(outs,0) if len(outs)>1 else outs[0];S.zero=[];del outs
            if l%ck_every==ck_every-1 or l==S.L-1:ck(l)
            if l%8==0:log('ablate layer',l,f'{time.time()-t0:.0f}s')
        res={}
        for g,idx in tg.items():
            h=S.norm(H[g][:,-1]);lp=torch.log_softmax(h@S.head.T,-1);P=len(idx)
            pid=torch.tensor([test[i]['pos_id'] for i in idx]);nid=torch.tensor([test[i]['neg_id'] for i in idx])
            for j,vi in enumerate([None]+VS[g]):
                s=lp[j*P:(j+1)*P];m=(s.gather(1,pid[:,None])-s.gather(1,nid[:,None]))[:,0]
                key=(g[0],'base' if vi is None else V[vi][1]);d=res.setdefault(key,{})
                for i,v in zip(idx,m.tolist()):d[i]=v
    return res,time.time()-t0
# ------------------------------------------------------------------ statistics (frozen with the prediction)
def holm(ps,alpha=0.05):
    ps=np.asarray(ps,float);m=len(ps);o=np.argsort(ps);ok=np.zeros(m,bool)
    for k,i in enumerate(o):
        if ps[i]<=alpha/(m-k):ok[i]=True
        else:break
    return ok
def boot_p(dp,dc,blocks,sign,B=2000,seed=0):
    """one-sided p of sign*(mean dp - mean over controls of mean dc) <= 0, resampling lexical blocks."""
    ub=sorted(set(blocks));ix={b:np.where(np.array(blocks)==b)[0] for b in ub};rng=np.random.default_rng(seed);le=0
    dc=np.asarray(dc).reshape(len(dc),-1) if len(dc) else np.zeros((0,len(dp)))
    for _ in range(B):
        sel=np.concatenate([ix[b] for b in rng.choice(ub,len(ub),replace=True)])
        st=sign*(dp[sel].mean()-(dc[:,sel].mean() if len(dc) else 0.0))
        le+=st<=0
    return (1+le)/(B+1)
def evaluate(P,R,test,A32,cfg):
    """R: {(task,label): {row_index: margin}}; returns the result dict (all numbers from the full TEST set)."""
    rows_t={t:[i for i,r in enumerate(test) if r['task']==t] for t in IC.HELDOUT}
    def d(t,lab,cls=None):
        b=R[(t,'base')];v=R[(t,lab)];return np.array([v[i]-b[i] for i in rows_t[t] if cls is None or test[i]['cls']==cls])
    def bl(t,cls=None):return [test[i]['block'] for i in rows_t[t] if cls is None or test[i]['cls']==cls]
    cells=P['random_cells']
    def ctrl_mat(t,cl,excl=None,cls=None):return np.stack([d(t,'rand|'+c,cls) for c in cells[f'{t}|L{cl}'] if c!=excl])
    prim=[p for p in P['predictions']]
    def test_one(t,lab,cl,sign,excl=None,cls=None):
        e=d(t,lab,cls);C=ctrl_mat(t,cl,excl,cls);eff=float(e.mean());cm=float(np.abs(C.mean(1)).max())
        return dict(eff=eff,ctrl_max=cm,p=boot_p(e,C,bl(t,cls),sign),sign_ok=bool(np.sign(eff)==sign),size_ok=bool(abs(eff)>cm))
    def fam_hits(fam):
        hh=holm([x['p'] for x in fam]) if fam else [];return sum(bool(h and x['sign_ok'] and x['size_ok']) for x,h in zip(fam,hh)),len(fam)
    out=dict(primary=[],secondary=[],controls={})
    pr=[dict(p,**test_one(p['task'],'pred|'+p['child'],p['cl'],p['sign'],cls=p.get('eval_cls'))) for p in prim]
    hold=holm([x['p'] for x in pr]) if pr else []
    for x,h in zip(pr,hold):x['holm']=bool(h);x['hit']=bool(h and x['sign_ok'] and x['size_ok'])
    out['primary']=pr;n=len(pr);hits=sum(x['hit'] for x in pr)
    # control hit rate: replicate r = r-th random control of each prediction's cell, leave-one-out pool, same Holm family size
    ch=0;ct=0
    for r in range(10):
        fam=[]
        for p in prim:
            c=cells[f"{p['task']}|L{p['cl']}"][r];fam.append(test_one(p['task'],'rand|'+c,p['cl'],p['sign'],excl=c,cls=p.get('eval_cls')))
        a_,b_=fam_hits(fam);ch+=a_;ct+=b_
    # position / matched controls: replicate j = j-th control of each prediction (family size <= n_primary, as predictions)
    pos_hits=pos_n=match_hits=match_n=0
    for kind,lab,J in (('position','pos|',2),('matched','match|',4)):
        for j in range(J):
            fam=[]
            for p in prim:
                cs=P['controls'][f"{p['task']}|{p['child']}"][kind]
                if j<len(cs):fam.append(test_one(p['task'],lab+cs[j],p['cl'],p['sign'],cls=p.get('eval_cls')))
            a_,b_=fam_hits(fam)
            if kind=='position':pos_hits+=a_;pos_n+=b_
            else:match_hits+=a_;match_n+=b_
    pf=[None]*pos_n;mf=[None]*match_n
    from scipy.stats import fisher_exact
    fp=float(fisher_exact([[hits,n-hits],[ch,ct-ch]],alternative='greater')[1]) if n and ct else 1.0
    prec=hits/n if n else 0.0;crate=ch/ct if ct else 0.0;prate=pos_hits/len(pf) if pf else 0.0;mrate=match_hits/len(mf) if mf else 0.0
    # secondary: twins / unconfirmed (sign accuracy, hit rule without Holm), near vs far
    for s in P['secondary']:
        key=f"{s['task']}|L{s['cl']}"
        if key not in cells or (s['task'],'sec|'+s['child']+'|'+s['slot']) not in R:continue
        x=test_one(s['task'],'sec|'+s['child']+'|'+s['slot'],s['cl'],s['sign'],cls=s.get('eval_cls'));out['secondary'].append(dict(s,**x,hit_noholm=bool(x['p']<0.05 and x['sign_ok'] and x['size_ok'])))
    nf={g:dict(n=sum(x['near_far']==g for x in pr),hits=sum(x['hit'] for x in pr if x['near_far']==g)) for g in ('near','far')}
    sign_acc=float(np.mean([x['sign_ok'] for x in pr])) if pr else None
    # recall vs independent 32B atlas (step A), DLA-screen baseline (atlas rule, own controls of step A)
    conf32=[k for k,v in A32['results'].items() if v['confirmed']];key=lambda k:(k.split('|')[0],k.split('|')[1])
    predset={(p['task'],p['child']) for p in prim};mapped={(s['task'],s['child']) for s in P['secondary'] if s['slot']=='old_unconfirmed'}|predset
    rec=sum(key(k) in predset for k in conf32);rec_any=sum(key(k) in mapped for k in conf32)
    atlas_rule_pred=sum(bool(abs(x['eff'])>=0.25 and abs(x['eff'])>=10*x['ctrl_max']) for x in pr)
    out['summary']=dict(n_primary=n,hits=hits,precision=prec,control_hits=ch,control_tests=ct,control_hit_rate=crate,fisher_p=fp,
        position_hits=pos_hits,position_tests=len(pf),position_hit_rate=prate,matched_hits=match_hits,matched_tests=len(mf),
        sign_accuracy=sign_acc,near_far=nf,
        recall=dict(confirmed_32B=len(conf32),in_primary=rec,in_any_mapped=rec_any,recall_primary=rec/len(conf32) if conf32 else None),
        dla_screen=dict(candidates=sum(len(v) for v in A32['candidates'].values()),confirmed=len(conf32),
                        rate=len(conf32)/max(1,sum(len(v) for v in A32['candidates'].values()))),
        predictions_atlas_rule=dict(confirmed=atlas_rule_pred,rate=atlas_rule_pred/n if n else None),
        cost=dict(atlas14_seconds=P['atlas14']['atlas_seconds'],atlas32_seconds=A32['seconds'],ablation_seconds=cfg.get('ablation_seconds'),
                  n_variants_child=cfg.get('n_variants'),child_forwards_for_selection=0))
    if n<6:v='UNDERPOWERED'
    else:v='I_SUPPORTED' if (prec>=0.5 and fp<0.05 and prec>prate and prec>mrate) else 'I_NOT_SUPPORTED'
    far=[x for x in pr if x['near_far']=='far'];nfh=sum(x['hit'] for x in far)
    vf='UNDERPOWERED' if len(far)<6 else ('I_SUPPORTED' if nfh/len(far)>=0.5 and nfh/len(far)>max(crate,prate,mrate) else 'I_NOT_SUPPORTED')
    out['summary']['matched_hit_rate']=mrate
    out['gate']=dict(verdict=v,verdict_far=dict(verdict=vf,n=len(far),hits=nfh),rule=P['criteria']['primary_gate'])
    return out
def main():
    IC.lowprio(2);P,psha=load_prediction()
    if not SMOKE and not (REVIEW.exists() and psha in REVIEW.read_text()):raise SystemExit(f'REFUSE: full run requires {REVIEW} containing the prediction sha256 (review H3)')
    O=IC.O;ck=Ckpt(O/'test_ckpt.json',meta=dict(prediction_sha=psha,child=IC.CHILD,smoke=SMOKE,small=IC.SMALL))
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    SA=SQ3.install()   # Qwen3 decoder layer (q_norm/k_norm), strict key check
    sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/IC.CHILD));fit,test,info=IC.rows(sh)
    if IC.rows_digest(fit,test)!=P['rows']['digest']:raise SystemExit('REFUSE: rebuilt rows differ from the frozen digest')
    # ---- A: independent child atlas (does not use P)
    SA.CONTRAST=dict(IC.HELD_CONTRAST);SA.OUT=O;tag='_atlasI';af=O/f'{IC.CHILD}{tag}.json'
    if IC.SMALL:tag='_atlasI_child';af=O/f'{IC.CHILD}{tag}.json'
    if not ck.done('atlas32'):
        SA.main(IC.CHILD,str(IC.K),str(IC.N_CTRL_ATLAS),str(IC.PER_TASK),tag,'hash','3')
        ck.put('atlas32',dict(file=os.path.relpath(af,ROOT),sha256=IC.sha_file(af)))
    A32=load(af);assert IC.sha_file(af)==ck.data['steps']['atlas32']['sha256'],'child atlas file changed'
    # ---- B: variants
    V=[]
    for p in P['predictions']:
        V.append((p['task'],'pred|'+p['child'],{p['cl']:[p['cn']]}))
        c=P['controls'][f"{p['task']}|{p['child']}"]
        for x in c['matched']:V.append((p['task'],'match|'+x,{NL(x)[0]:[NL(x)[1]]}))
        for x in c['position']:V.append((p['task'],'pos|'+x,{NL(x)[0]:[NL(x)[1]]}))
    for k,cs in P['random_cells'].items():
        t=k.split('|')[0]
        for x in cs:V.append((t,'rand|'+x,{NL(x)[0]:[NL(x)[1]]}))
    for s in P['secondary']:
        if f"{s['task']}|L{s['cl']}" in P['random_cells']:V.append((s['task'],'sec|'+s['child']+'|'+s['slot'],{s['cl']:[s['cn']]}))
    seen=set();V=[v for v in V if not ((v[0],v[1]) in seen or seen.add((v[0],v[1])))]
    if not V:raise SystemExit('nothing to ablate')
    sig=dict(psha=psha,n=len(V),labels=IC.sha_obj([(a,b) for a,b,_ in V]))
    if not ck.done('ablation'):
        S=SA.Streamer(ROOT/'models'/IC.CHILD);CK=O/'test_ablation.partial.pt'
        R,sec=ablate(S,test,V,CK,sig,int(os.environ.get('STREAM_CHUNK_ROWS','96')))
        ck.put('ablation',dict(seconds=sec,n_variants=len(V),margins={f'{t}||{lab}':{str(i):v for i,v in d.items()} for (t,lab),d in R.items()}))
        CK.unlink(missing_ok=True);del S
    M=ck.data['steps']['ablation'];R={tuple(k.split('||')):{int(i):v for i,v in d.items()} for k,d in M['margins'].items()}
    res=evaluate(P,R,test,A32,dict(ablation_seconds=M['seconds'],n_variants=M['n_variants']))
    out=dict(test='I3 held-out atlas inheritance (Qwen3 replication of I)',prediction_sha256=psha,parent=IC.PARENT,child=IC.CHILD,smoke=bool(SMOKE),small=IC.SMALL,
             criteria=P['criteria'],**res,verdict=res['gate']['verdict']+(' (SMOKE: code path only)' if SMOKE else ''),
             finished=time.strftime('%Y-%m-%d %H:%M:%S'),code_sha=IC.sha_file(Path(__file__)))
    save(O/'result.json',out);S_=out['summary']
    md=[f"# Test I3 (Qwen3-14B -> Qwen3-32B) — {out['verdict']}",f"prediction sha256 `{psha}`",'',
        f"primary predictions {S_['n_primary']}, hits {S_['hits']} (precision {S_['precision']:.2f}); random-control hit rate {S_['control_hit_rate']:.3f} "
        f"({S_['control_hits']}/{S_['control_tests']}), Fisher p={S_['fisher_p']:.3g}; position controls {S_['position_hits']}/{S_['position_tests']}",
        f"recall vs independent 32B atlas: {S_['recall']}",f"DLA screen confirmation rate {S_['dla_screen']}; predictions under atlas rule {S_['predictions_atlas_rule']}",
        f"cost: {S_['cost']}",'','| task | parent | child | sign | eff | ctrl_max | p | Holm | hit |','|---|---|---|---|---|---|---|---|---|']
    md+=[f"| {x['task']} | {x['parent']} | {x['child']} | {x['sign']} | {x['eff']:.3f} | {x['ctrl_max']:.3f} | {x['p']:.4f} | {x['holm']} | {x['hit']} |" for x in out['primary']]
    (O/'RESULT.md').write_text('\n'.join(md)+'\n',encoding='utf-8');log('VERDICT',out['verdict'],S_)
if __name__=='__main__':main()

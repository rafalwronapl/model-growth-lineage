"""TEST I3 (replication on Qwen3-14B -> Qwen3-32B; generated from frozen heavy_I_predict.py, see heavy_I3_common).
Original docstring (read Qwen3 for Qwen2.5, I_qwen3 for I, l+24 map):
Test I, stage PROGNOZA (frozen prediction; 0 forward passes of the child model Qwen2.5-32B).

1. Exposure check (heavy_I_common.exposure_report): every held-out task must be absent from all 14B/32B artefacts -> abort otherwise.
2. 14B atlas on the HELD-OUT tasks: atlas.stream_atlas.main unchanged (K=4, 5 controls, 48 FIT + 48 TEST rows/task, battery v3,
   hash split), with stream_atlas.CONTRAST/OUT patched to the held-out tasks / analysis/atlas/heavy_1110/I/. Forwards of 14B only
   (allowed: 14B is not the object of the test). Resumable through stream_atlas' own partial.pt checkpoint.
3. Prediction rule (frozen 11.11 before any run): every 14B neuron CONFIRMED by the atlas rule on a held-out task t ->
   prediction (32B neuron, t, sign) for each 'old' slot = same index at child_layers(l) (copy_fate depth map; l+16 for l>=32),
   sign = sign of the 14B ablation effect. Secondary (reported separately, not in the primary gate): width twin index+13824 at the same
   child layer; and all unconfirmed 14B candidates (exploratory).
4. Weights only (no forwards): cos(gate row), cos(up row), cos(down col) between parent and predicted child neuron, with a null of
   200 random child indices of the same layer (z). DESCRIPTIVE ONLY, not used to filter predictions.
5. Frozen 32B control sets (from weights, seeded): per prediction 4 neurons matched on ||w_down|| in the same child layer, position
   controls same index at child layer -1/+1; per (task, child layer) 10 uniformly random neurons. Criteria of the test are frozen here.
Output: analysis/atlas/heavy_1110/I/prediction.json (+ prediction.sha256). sha256 = sha of the canonical JSON without the 'sha256'
field. Never overwritten once written (re-run -> verifies and exits).
Usage: python -m atlas.heavy_I_predict   (SMOKE=1 TODO_SMOKE=8 [I_SMOKE_SMALL=1] for smoke)
"""
import sys,os,json,time
from pathlib import Path
import numpy as np,torch
from atlas.heavy_common import ROOT,SMOKE,save,load,log
from atlas import heavy_I3_common as IC
from atlas import stream_atlas_q3 as SQ3
from atlas.todo_common import Ckpt
CRITERIA=dict(
 effect='mean change of log p(pos)-log p(neg) margin, last-token zero ablation of the down_proj input, TEST rows of the task',
 unit_bootstrap='lexical block (r["block"]) of the v3 battery; B=2000, seed 0',
 hit=('prediction p is a HIT iff (a) sign(eff_p)==predicted sign, (b) one-sided block-bootstrap p-value of '
      's*(eff_p - mean eff of the 10 random controls of its (task, child layer)) <= 0, Holm-corrected over ALL primary predictions, <0.05, '
      'and (c) |eff_p| > max |eff| over those random controls'),
 control_hit_rate=('the same rule applied to every random control c of a (task, layer) cell, with the sign of the prediction(s) of that cell, '
      'its own leave-one-out control pool, and Holm over the same number of tests as the primary family'),
 eval_rows=('neuron confirmed by the pooled atlas branch: all TEST rows of the task; confirmed only by the per-class branch: TEST rows of '
      'its dominant class (eval_cls), sign = sign of that class effect (review H1)'),
 primary_gate=('I_SUPPORTED iff n_primary >= 6 AND precision = hits/n_primary >= 0.5 AND one-sided Fisher exact test of hits vs '
      'random-control hits p < 0.05 AND precision > hit rate of position controls AND precision > hit rate of ||w_down||-matched controls; '
      'every control family = replicates with one control per prediction, Holm family size <= n_primary (review H4)'),
 far_only='same gate on FAR tasks only = pre-registered co-primary report verdict_far; NEAR reported separately (review M2)',
 wording='a HIT is weaker than the atlas confirmation rule; report as "prediction exceeds same-layer controls" (review M1)',
 underpowered='n_primary < 6 -> verdict UNDERPOWERED (no claim either way)',
 negative='n_primary >= 6 and gate false -> I_NOT_SUPPORTED on held-out tasks (reported as such)',
 recall=('recall = fraction of neurons CONFIRMED by the independent 32B atlas (stream_atlas.main on the same held-out rows, K=4) that '
      'are primary predictions (same task, layer, index); also fraction that are any mapped 14B index (old slot, any candidate)'),
 dla_baseline=('confirmation rate (atlas rule) of the independent 32B DLA/CON screen candidates vs of the primary predictions, '
      'both under the atlas rule |eff|>=0.25 and >=10x control max; screen candidates with the 5 atlas controls of step A, predictions with the '
      '10 random controls of their cell (descriptive; different control counts are reported)'),
 cost='seconds of 14B atlas (prediction) vs seconds of 32B screen pass; number of 32B ablation variants needed',
 secondary=['twin slot hit rate','sign accuracy (sign only, no size condition)','near vs far tasks separately','weight cos vs hit'],
)
def child_weights(W,l):
    g=W.get(f'model.layers.{l}.mlp.gate_proj.weight');u=W.get(f'model.layers.{l}.mlp.up_proj.weight');d=W.get(f'model.layers.{l}.mlp.down_proj.weight')
    return g,u,d
def cosv(a,B):return (B@a)/(B.norm(dim=-1)*a.norm()+1e-12)
def main():
    IC.lowprio(2);O=IC.O
    # I3: a FULL prediction run requires the independent code review marker containing the sha256 of every I3 script
    CR=ROOT/'analysis'/'audyt_20261110_claude'/'I3_CODE_REVIEW_RESOLVED'
    if not SMOKE:
        need=[IC.sha_file(ROOT/'atlas'/f) for f in ('heavy_I3_predict.py','heavy_I3_test.py','heavy_I3_common.py','stream_atlas_q3.py')]
        if not (CR.exists() and all(h in CR.read_text() for h in need)):raise SystemExit(f'REFUSE: full I3 run requires {CR} with the sha256 of the I3 scripts')
    if IC.PRED_F.exists():
        P=load(IC.PRED_F);s=P.pop('sha256');assert IC.sha_obj(P)==s,'prediction.json exists but sha mismatch!'
        log('prediction already frozen',s,'-> nothing to do');return
    ck=Ckpt(O/'predict_ckpt.json',meta=dict(parent=IC.PARENT,child=IC.CHILD,heldout=IC.HELDOUT,per_task=IC.PER_TASK,K=IC.K,smoke=SMOKE,small=IC.SMALL))
    # ---- 1. exposure
    if not ck.done('exposure'):
        rep=IC.exposure_report(strict=True);ck.put('exposure',rep);log('exposure ok',rep['n_files'],'files, hits',rep['hits'])
    # ---- rows (tokenizer only)
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim,Weights
    sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/IC.PARENT));fit,test,info=IC.rows(sh);dig=IC.rows_digest(fit,test)
    if not ck.done('rows'):ck.put('rows',dict(digest=dig,split_info=info))
    assert ck.data['steps']['rows']['digest']==dig,'rows changed between runs'
    # ---- 2. 14B atlas on held-out tasks (stream_atlas.main, unchanged code)
    SA=SQ3.install()   # Qwen3 decoder layer (q_norm/k_norm), strict key check
    SA.CONTRAST=dict(IC.HELD_CONTRAST);SA.OUT=O;tag='_atlasI';af=O/f'{IC.PARENT}{tag}.json'
    if not ck.done('atlas14'):
        t0=time.time();SA.main(IC.PARENT,str(IC.K),str(IC.N_CTRL_ATLAS),str(IC.PER_TASK),tag,'hash','3')
        a=load(af);assert a and a.get('battery_version')==3,'14B atlas output missing'
        ck.put('atlas14',dict(file=os.path.relpath(af,ROOT),sha256=IC.sha_file(af),seconds=time.time()-t0,atlas_seconds=a['seconds']))
    a=load(af);assert IC.sha_file(af)==ck.data['steps']['atlas14']['sha256'],'14B atlas file changed'
    assert all(a['split_info'][t]['shared_blocks']==[] for t in IC.HELDOUT if t in a['split_info']),'FIT/TEST blocks shared'
    # ---- 3. prediction rule
    import re
    conf=[];cands=[]
    for k,v in a['results'].items():
        t,nm,src=k.split('|');l,n=map(int,re.match(r'L(\d+)N(\d+)',nm).groups())
        pooled=bool(abs(v['effect'])>=0.25 and abs(v['effect'])>=10*v['ctrl_max'] and v['sign_agree']>=0.8)
        bc=v.get('by_class',{});dc=None if pooled or not bc else max(bc,key=lambda c:abs(bc[c]))
        eff=v['effect'] if dc is None else bc[dc]   # review H1: class-branch confirmations are predicted/tested on their dominant class
        rec=dict(task=t,parent=nm,src=src,l=l,n=n,effect=eff,eval_cls=dc,pooled_effect=v['effect'],sign_agree=v['sign_agree'],ctrl_max=v['ctrl_max'],confirmed=v['confirmed'])
        (conf if v['confirmed'] else cands).append(rec)
    preds=[];sec=[]
    for c in conf:
        s=1 if c['effect']>0 else -1
        for cl in IC.child_layers(c['l']):
            preds.append(dict(task=c['task'],near_far='near' if c['task'] in IC.HELDOUT_NEAR else 'far',parent=c['parent'],parent_effect=c['effect'],
                              parent_src=c['src'],eval_cls=c['eval_cls'],child=f'L{cl}N{c["n"]}',cl=cl,cn=c['n'],slot='old',sign=s,primary=True))
            tw=IC.twin(c['n'])
            if tw is not None:sec.append(dict(preds[-1],child=f'L{cl}N{tw}',cn=tw,slot='twin',primary=False))
    for c in cands:
        s=1 if c['effect']>0 else -1
        for cl in IC.child_layers(c['l']):sec.append(dict(task=c['task'],near_far='near' if c['task'] in IC.HELDOUT_NEAR else 'far',parent=c['parent'],parent_effect=c['effect'],
                              parent_src=c['src'],eval_cls=c['eval_cls'],child=f'L{cl}N{c["n"]}',cl=cl,cn=c['n'],slot='old_unconfirmed',sign=s,primary=False))
    # dedup identical (task, child) primaries (two parents cannot share an index in one layer, but keep the guard)
    seen=set();preds=[p for p in preds if not ((p['task'],p['child']) in seen or seen.add((p['task'],p['child'])))]
    # ---- 4./5. weights of parent and child (no forwards): descriptive cos + frozen control sets
    Wp=Weights(ROOT/'models'/IC.PARENT);Wc=Weights(ROOT/'models'/IC.CHILD);NL=json.load(open(ROOT/'models'/IC.CHILD/'config.json'))['num_hidden_layers']
    if not ck.done('weights'):
        wres={};ctrl={};cells={};t0=time.time();PC={}
        byl={}
        for p in preds+sec:byl.setdefault(p['cl'],[]).append(p)
        allp={(p['task'],p['cl'],p['cn']) for p in preds}
        for cl in sorted(byl):
            g,u,d=child_weights(Wc,cl);ff=g.shape[0];wn=d.norm(dim=0);rg=np.random.default_rng(1111*1000+cl);null_idx=rg.choice(ff,200,replace=False)
            for p in byl[cl]:
                pl=int(p['parent'][1:].split('N')[0]);pn=int(p['parent'].split('N')[1])
                if pl not in PC:PC.clear();PC[pl]=child_weights(Wp,pl)
                gp,up,dp=PC[pl][0][pn],PC[pl][1][pn],PC[pl][2][:,pn]
                dd=min(gp.shape[0],g.shape[1]);r={}
                for nm,a_,B in (('gate',gp[:dd],g[:,:dd]),('up',up[:dd],u[:,:dd]),('down',dp[:dd],d[:dd].T)):
                    cs=cosv(a_,B);x=float(cs[p['cn']]);nl=cs[null_idx].numpy();r[nm]=dict(cos=x,z=float((x-nl.mean())/(nl.std()+1e-12)))
                wres[f"{p['task']}|{p['child']}|{p['slot']}"]=r
            for p in [q for q in byl[cl] if q['primary']]:
                n=p['cn'];dist=np.abs(np.log(wn.numpy()/float(wn[n])));
                ex=[q[2] for q in allp if q[1]==cl]+[n];dist[ex]=np.inf;tw=IC.twin(n)
                if tw is not None and tw<ff:dist[tw]=np.inf
                match=[int(j) for j in np.argsort(dist)[:4]]
                pos=[f'L{x}N{n}' for x in (cl-1,cl+1) if 0<=x<NL and (p['task'],x,n) not in allp]
                ctrl[f"{p['task']}|{p['child']}"]=dict(matched=[f'L{cl}N{j}' for j in match],position=pos)
                key=f"{p['task']}|L{cl}"
                if key not in cells:
                    rg2=np.random.default_rng(int(IC.sha_obj(['I-rand',p['task'],cl])[:8],16));pool=np.setdiff1d(np.arange(ff),np.array(ex+match))
                    cells[key]=[f'L{cl}N{int(j)}' for j in rg2.choice(pool,10,replace=False)]
            del g,u,d;log('weights layer',cl,f'{time.time()-t0:.0f}s')
        ck.put('weights',dict(weights=wres,controls=ctrl,random_cells=cells,seconds=time.time()-t0))
    W=ck.data['steps']['weights']
    for p in preds+sec:p['weights']=W['weights'].get(f"{p['task']}|{p['child']}|{p['slot']}")
    P=dict(test='I3 (article L, replication of I): held-out atlas inheritance Qwen3-14B -> Qwen3-32B',parent=IC.PARENT,child=IC.CHILD,smoke=bool(SMOKE),small=IC.SMALL,
           heldout=dict(far=IC.HELDOUT_FAR,near=IC.HELDOUT_NEAR,contrast=IC.HELD_CONTRAST,exposed_tasks=IC.EXPOSED,exposure=ck.data['steps']['exposure']),
           rows=dict(per_task=IC.PER_TASK,battery=3,split_mode='hash',rng=11,digest=dig),
           rule=('every Qwen3-14B neuron confirmed by the stream_atlas rule on a held-out task -> same index at child_layers(l) '
                 "('0-7:0;8-31:0,24;32-39:24'), sign of the 14B ablation effect"),
           atlas14=ck.data['steps']['atlas14'],n_primary=len(preds),predictions=preds,secondary=sec,
           controls=W['controls'],random_cells=W['random_cells'],criteria=CRITERIA,
           code={f:IC.sha_file(ROOT/'atlas'/f) for f in ('heavy_I3_predict.py','heavy_I3_test.py','heavy_I3_common.py','stream_atlas.py','stream_atlas_q3.py','tasks.py','stream_redundancy.py')},
           frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'),child_forwards=0,
           verdict=f'frozen ({len(preds)} primary predictions)')
    s=IC.sha_obj(P);P['sha256']=s;save(IC.PRED_F,P);(IC.O/'prediction.sha256').write_text(s+'\n')
    log('PREDICTION FROZEN',s,'n_primary',len(preds),'secondary',len(sec))
    for p in preds:log(' ',p['task'],p['parent'],'->',p['child'],'sign',p['sign'],'cos(down)',round(p['weights']['down']['cos'],3) if p['weights'] else None)
if __name__=='__main__':main()

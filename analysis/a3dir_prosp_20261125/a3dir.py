"""A3-DIR (25.11.2026): does a TRUE depth copy keep the parent's compensation ratio r = 1 - d/a better than NON-lineage neurons
of the same child layer matched on write direction (cos of w_down), write norm, direct effect a (DLA, frozen final norm) and sign?
PREREG: analysis/a3dir_prosp_20261125/PREREG.md (frozen by FROZEN.json).  Exploratory precursor (0 forwards):
analysis/atlas/heavy_1110/A3_dirctrl_explore/ (A3 controls were matched on |act|,||w_down|| only; median |cos| 0.01).

Families/pairs (frozen lists, sha-checked, no selection on any A3 outcome):
  Qwen2.5-14B -> Qwen2.5-32B : analysis/atlas/lineage/COMP_PAIRS_FROZEN.json (51 pairs, copy = L+16 same index, twin listed)
  Qwen3-14B   -> Qwen3-32B   : the 15 pairs of analysis/atlas/heavy_1110/A3_qwen3/result.json['pairs'] (copy = L+24 same index)
NEW CELLS: fresh prompt sets paper_gen seed=23 (A3/A3Q3 used seed=11), 60 per class; cells = (pair, class); inclusion
  |a_parent| >= 0.3 and |a_copy| >= 0.3 measured on the fresh prompts (same rule as A3; secondary: parent-only).
Measurement (atlas.decomp_pron machinery, unchanged): base pass with layer streaming; d_full = margin after exact last-token
  zero-ablation - base; a = frozen-denominator direct term (DP.direct_terms).  r = 1 - mean(d)/mean(a) per cell.
Partners (selected AFTER the child base pass, BEFORE any child ablation; uses only weights + base activations, never d):
  pool = all neurons of the copy's child layer except: the copy, its twin (Qwen2.5: listed twin = n+13824; Qwen3: twin map not deterministic -> the WHOLE new block 17408..25599 is excluded), and every
  copy/twin of any frozen pair in that layer (lineage-selected neurons).  eligible = sign(a_j) == sign(a_copy) for the cell's
  class (a_j exact from base cache, no forward) AND j among the NCOS=64 pool neurons with the highest cos(w_j,w_copy)
  (direction first; design constant, not a decision threshold).  distance = |ln(|a_j|/|a_copy|)| + |ln(||w_j||/||w_copy||)| + (1 - cos(w_j,w_copy)).
  K=3 nearest per cell.  Partner d is then measured exactly like the copy (same prompts, same layer group).
Primary statistic per included cell: delta = mean_k |r_k - r_parent| - |r_copy - r_parent|  (>0: copy keeps r better).
  Pooled over both families; 95% CI = cluster bootstrap over parent neurons, stratified by family, 10000 draws, seed 0.
  Verdict by the CI only (zasada C, no margins): CI_low>0 COPY_CLOSER ; CI_high<0 PARTNERS_CLOSER ; else INCONCLUSIVE.
Modes: --selftest (synthetic, no model) | --smoke (tiny real: Qwen2.5-0.5B as parent AND child, copy==parent -> D_copy=0)
       --run (all units, resumable; units/*.json) | --analyze (result.json)."""
import os,sys,json,time,hashlib,argparse
from pathlib import Path
import numpy as np
D=Path(__file__).resolve().parent;ROOT=D.parents[1];sys.path.insert(0,str(ROOT))
SEED=23;PER=60;K=3;NCOS=64;THR=0.3;NB=10000
FAM={'qwen25':dict(parent='Qwen2.5-14B',child='Qwen2.5-32B',shift=16,twin_off=None,excl_range=None,
                   pairs_file=ROOT/'analysis/atlas/lineage/COMP_PAIRS_FROZEN.json',sha='e5e7f640d668e0b90a57397c94635a8823722f18f3ba1650ed8a847d1c15c47c'),
     'qwen3':dict(parent='Qwen3-14B',child='Qwen3-32B',shift=24,twin_off=None,excl_range=(17408,25600),
                  pairs_file=ROOT/'analysis/atlas/heavy_1110/A3_qwen3/result.json',sha='97f4e57f59ad850e81123768cb97bb09bb8b0fe8b03ddd2394ba2d6aed98a87a')}
TASK={'female':'pronoun_so','male':'pronoun_so','pronoun_so':'pronoun_so','plural_verb':'sva','singular_verb':'sva','attractor':'sva','sva_was':'sva',
      'yes':'yesno','no':'yesno','yesno':'yesno','capital':'capital','blank':'blank','reflexive':'reflexive'}
def log(*a):
    s=time.strftime('%m-%d %H:%M:%S ')+' '.join(map(str,a));print(s,flush=True)
def save(p,o):
    p=Path(p);t=p.with_suffix(p.suffix+'.tmp');json.dump(o,open(t,'w',encoding='utf-8'),indent=1);os.replace(t,p)
def parse(s):l,n=s[1:].split('N');return int(l),int(n)
# ---------------------------------------------------------------- pure functions (selftested)
def pairs_for(fam):
    F=FAM[fam];raw=F['pairs_file'].read_bytes()
    if F['sha']:assert hashlib.sha256(raw).hexdigest()==F['sha'],'frozen pairs changed'
    P=json.loads(raw)['pairs'];out=[]
    for p in P:
        lp,n=parse(p['parent']);lc,nc=parse(p['copy']);assert lc==lp+F['shift'] and nc==n,p
        tw=parse(p['twin'])[1] if p.get('twin') else (n+F['twin_off'] if F['twin_off'] else None)
        out.append(dict(parent=p['parent'],copy=p['copy'],twin=tw,task=TASK[p['concept']]))
    return out
def a_all(A,Wd,g,du,var,eps):
    """exact frozen direct term of zero-ablating every neuron j: -(act_j * (w_j . (g*du))) / sqrt(var+eps)  -> (P,ff)"""
    return -(A*((g[None]*du)@Wd))/np.sqrt(var+eps)[:,None]
def select_partners(a_cls,wn,cosc,c,excl,k=K):
    """a_cls (ff,) class-mean a of every neuron, wn (ff,) norms, cosc (ff,) cos to the copy column; c copy index."""
    ac=a_cls[c];pool=np.ones(len(a_cls),bool);pool[list(excl)]=False;pool[c]=False
    cs=np.where(pool,cosc,-np.inf);top=np.argsort(-cs)[:NCOS];inn=np.zeros(len(a_cls),bool);inn[top]=True;inn&=pool   # direction first: NCOS highest cos
    ok=inn&(np.sign(a_cls)==np.sign(ac))&(a_cls!=0)
    dist=np.abs(np.log(np.abs(a_cls)/abs(ac)+1e-30))+np.abs(np.log(wn/wn[c]))+(1-cosc);dist[~ok]=np.inf
    o=[int(j) for j in np.argsort(dist)[:k] if np.isfinite(dist[j])];return o,[float(dist[j]) for j in o]
def r_se(d,a,blocks,B=500,seed=0):
    d=np.asarray(d,float);a=np.asarray(a,float);r=1-d.mean()/a.mean();bl=np.asarray(blocks);ub=np.unique(bl);rng=np.random.default_rng(seed)
    ix={b:np.where(bl==b)[0] for b in ub};s=[]
    for _ in range(B):
        i=np.concatenate([ix[b] for b in rng.choice(ub,len(ub))]);s.append(1-d[i].mean()/a[i].mean())
    return float(r),float(np.std(s))
def delta_stats(cells,nb=NB,seed=0):
    """cells: dicts with fam,pair,delta. Cluster bootstrap over pairs stratified by family."""
    cs=[c for c in cells if c.get('delta') is not None]
    if not cs:return dict(n_cells=0,verdict='NO_CELLS')
    rng=np.random.default_rng(seed);by={}
    for c in cs:by.setdefault(c['fam'],{}).setdefault(c['pair'],[]).append(c['delta'])
    m=[];md=[]
    for _ in range(nb):
        v=[]
        for f,pp in by.items():
            ks=list(pp);v+=[x for i in rng.choice(len(ks),len(ks)) for x in pp[ks[i]]]
        m.append(np.mean(v));md.append(np.median(v))
    x=np.array([c['delta'] for c in cs]);lo,hi=np.percentile(m,[2.5,97.5])
    return dict(n_cells=len(cs),n_pairs=sum(len(p) for p in by.values()),mean=float(x.mean()),ci_mean=[float(lo),float(hi)],
                median=float(np.median(x)),ci_median=[float(np.percentile(md,2.5)),float(np.percentile(md,97.5))],share_pos=float((x>0).mean()),
                verdict='COPY_CLOSER' if lo>0 else 'PARTNERS_CLOSER' if hi<0 else 'INCONCLUSIVE')
# ---------------------------------------------------------------- measurement
def stream(model):
    from atlas import nommap_e3;nommap_e3.install(force=True)         # weights read WITHOUT mmap
    from atlas import decomp_pron as DP
    if model.startswith('Qwen3'):
        from atlas.heavy_A3_comp_qwen3 import Stream3;return DP,Stream3(ROOT/'models'/model)
    return DP,DP.Stream(ROOT/'models'/model)
def measure(model,role,task,targets,excl_by_layer,out_f,per=PER,seed=SEED):
    """role parent: ablate targets. role child: targets = copies; partners selected per (copy,class), then ablated."""
    import torch
    from atlas import paper_gen as G
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    DP,S=stream(model);shim=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
    rows=G.build_rows(shim,task,seed=seed,per_class=per);cls=np.array([r['cls'] for r in rows]);blocks=np.array([r['block'] for r in rows])
    tl=sorted({parse(t)[0] for t in targets});nt={l:sorted({parse(t)[1] for t in targets if parse(t)[0]==l}) for l in tl}
    spec=dict(n_ctrl=1);spec['_key']=DP.sha(dict(t=sorted(targets),task=task,per=per,seed=seed,role=role,v='a3dir1'));spec['_model']=model
    cache=D/'cache'/f'{model}_{role}_{task}.pt';cache.parent.mkdir(exist_ok=True)
    C=DP.base_pass(S,rows,tl,nt,spec,cache);mb=C['margin_base']
    out=dict(model=model,role=role,task=task,seed=seed,n_prompts=len(rows),texts_sha256=DP.sha([r['text'] for r in rows]),cls=cls.tolist(),blocks=blocks.tolist(),neurons={},partners={})
    g=S.g.float().numpy();du=C['du'].float().numpy();var=C['var_fin'].float().numpy()
    for l in tl:
        abl=list(nt[l])
        if role=='child':
            Wd=S.W.get(f'model.layers.{l}.mlp.down_proj.weight').float();A=C['act'][l].float()
            aa=a_all(A.numpy(),Wd.numpy(),g,du,var,S.eps);wn=Wd.norm(dim=0).numpy()
            for n in nt[l]:
                wc=Wd[:,n];cosc=((wc[None]@Wd)[0]/(Wd.norm(dim=0)*wc.norm())).numpy()
                for c in sorted(set(cls)):
                    js,ds=select_partners(aa[cls==c].mean(0),wn,cosc,n,excl_by_layer.get(l,set()))
                    out['partners'][f'L{l}N{n}|{c}']=[dict(neuron=f'L{l}N{j}',dist=d,cos=float(cosc[j]),norm_ratio=float(wn[j]/wn[n]),a_proxy=float(aa[cls==c,j].mean())) for j,d in zip(js,ds)]
                    abl+=[j for j in js if j not in abl]
            for j in abl:C['wcols'][l].setdefault(j,Wd[:,j].clone())
            del Wd,A,aa
        var_=[(f'L{l}N{j}',[(j,1.0)],False) for j in abl];log(model,role,task,f'L{l}',len(var_),'ablations')
        M,chk=DP.run_group(S,C,rows,l,var_,1200,2e-3)
        for i,(lab,ed,_) in enumerate(var_):
            d=(M[i]-mb).numpy();a,_=DP.direct_terms(S,C,dict(layer=l,edit=ed));a=a.numpy()
            out['neurons'][lab]=dict(d=[round(float(x),6) for x in d],a=[round(float(x),6) for x in a])
        save(out_f.with_suffix('.partial.json'),out)
    out['done']=True;save(out_f,out);out_f.with_suffix('.partial.json').unlink(missing_ok=True);cache.unlink(missing_ok=True);return out
def units(fam):
    ps=pairs_for(fam);bt={}
    for p in ps:bt.setdefault(p['task'],[]).append(p)
    return ps,bt
def _one(fam,task,role):
    import torch,psutil
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','3')));run(only=[fam],task_role=(task,role))
def run(only=None,per=PER,task_role=None):
    import torch,psutil
    try:psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','3')));U=D/'units';U.mkdir(exist_ok=True)
    for fam in (only or FAM):
        F=FAM[fam];ps,bt=units(fam)
        for task,pp in sorted(bt.items()):
            for role in ('parent','child'):
                if task_role and (task,role)!=task_role:continue
                f=U/f'{fam}_{task}_{role}.json'
                if f.exists() and json.load(open(f)).get('done'):continue
                ex={}
                for p in ps:
                    l,n=parse(p['copy']);ex.setdefault(l,set()).add(n)
                    if p['twin'] is not None:ex[l].add(p['twin'])
                    if F['excl_range']:ex[l]|=set(range(*F['excl_range']))
                tg=[p['parent'] if role=='parent' else p['copy'] for p in pp]
                t0=time.time();log('unit start',f.name)
                if os.environ.get('A3DIR_INPROC')=='1':measure(F[role],role,task,sorted(set(tg)),ex,f,per=per)
                else:
                    import subprocess;rc=subprocess.call([sys.executable,'-u',__file__,'--unit',fam,task,role])
                    if rc!=0:raise SystemExit(f'unit {f.name} rc={rc}')
                log('unit done',f.name,f'{time.time()-t0:.0f}s')
# ---------------------------------------------------------------- analysis
def cells_of(fam,U):
    ps,bt=units(fam);out=[]
    for task,pp in bt.items():
        fp,fc=U/f'{fam}_{task}_parent.json',U/f'{fam}_{task}_child.json'
        if not(fp.exists() and fc.exists()):continue
        P=json.load(open(fp));Cc=json.load(open(fc));cl=np.array(P['cls']);bl=np.array(P['blocks']);assert P['texts_sha256']==Cc['texts_sha256'] or task=='t','parent/child prompts differ'
        clc=np.array(Cc['cls']);blc=np.array(Cc['blocks'])
        def rr(Mx,lab,c,clx,blx):
            m=clx==c;d=np.array(Mx['neurons'][lab]['d'])[m];a=np.array(Mx['neurons'][lab]['a'])[m];r,se=r_se(d,a,blx[m]);return float(a.mean()),r,se
        for p in pp:
            for c in sorted(set(cl)):
                ap,rp,sp=rr(P,p['parent'],c,cl,bl);ac,rc,sc=rr(Cc,p['copy'],c,clc,blc)
                prt=[];
                for q in Cc['partners'].get(f"{p['copy']}|{c}",[]):
                    aq,rq,sq=rr(Cc,q['neuron'],c,clc,blc);prt.append(dict(q,a=aq,r=rq,se=sq,D=abs(rq-rp)))
                Dc=abs(rc-rp);Dp=float(np.mean([x['D'] for x in prt])) if prt else None
                out.append(dict(fam=fam,pair=p['parent'],copy=p['copy'],task=task,cls=c,a_parent=ap,a_copy=ac,r_parent=rp,r_copy=rc,se_parent=sp,se_copy=sc,
                    D_copy=Dc,D_partner=Dp,delta=None if Dp is None else Dp-Dc,partners=prt,
                    included=abs(ap)>=THR and abs(ac)>=THR,included_parent_only=abs(ap)>=THR))
    return out
def analyze(U=None):
    U=U or D/'units';cells=[c for f in FAM for c in cells_of(f,U)]
    inc=[c for c in cells if c['included']];po=[c for c in cells if c['included_parent_only']]
    bal=[x for c in inc for x in c['partners']]
    R=dict(n_cells=len(cells),primary=delta_stats(inc),parent_only=delta_stats(po),
           by_family={f:delta_stats([c for c in inc if c['fam']==f]) for f in FAM},
           partners_a03_advisory=delta_stats([dict(c,delta=(float(np.mean([x['D'] for x in c['partners'] if abs(x['a'])>=THR]))-c['D_copy']) if any(abs(x['a'])>=THR for x in c['partners']) else None) for c in inc]),
           no_last_layer=delta_stats([c for c in inc if parse(c['copy'])[0]!=63]),
           balance=dict(n_partners=len(bal),median_cos=float(np.median([x['cos'] for x in bal])) if bal else None,
                        median_abs_log_a_ratio=float(np.median([abs(np.log(abs(x['a'])/abs(c['a_copy']))) for c in inc for x in c['partners']])) if bal else None,
                        median_norm_ratio=float(np.median([x['norm_ratio'] for x in bal])) if bal else None,
                        cells_without_partner=sum(1 for c in inc if not c['partners'])),cells=cells)
    from scipy.stats import spearmanr
    pr=[(x['cos'],x['D']) for c in inc for x in c['partners']]
    R['dose_cos_vs_D']=dict(n=len(pr),spearman=float(spearmanr(*zip(*pr))[0]) if len(pr)>3 else None,
        note='secondary: does a partner closer in write direction keep r_parent better? (negative rho = yes); copy-parent cos ~0.73-0.84 lies outside the partner range')
    R['verdict']=R['primary']['verdict'];save(D/'result.json',R);return R
# ---------------------------------------------------------------- selftest (no model) and tiny smoke
def selftest():
    global pairs_for
    rng=np.random.default_rng(1);ff=50;a=rng.normal(size=ff);a[3]=1.0;wn=np.ones(ff);cosc=rng.uniform(-.2,.2,ff);cosc[7]=0.9;a[7]=1.05
    js,_=select_partners(a,wn,cosc,3,{5});assert js[0]==7 and 3 not in js and 5 not in js and all(np.sign(a[j])>0 for j in js)
    a2=-np.abs(a);a2[3]=1.0;assert select_partners(a2,wn,cosc,3,set())[0]==[]           # no same-sign neuron -> no partner
    A=rng.normal(size=(4,6));Wd=rng.normal(size=(5,6));g=rng.uniform(.5,1.5,5);du=rng.normal(size=(4,5));var=rng.uniform(1,2,4)
    ref=np.array([[-((g*(A[p,j]*Wd[:,j]))*du[p]).sum()/np.sqrt(var[p]+1e-6) for j in range(6)] for p in range(4)]);assert np.allclose(a_all(A,Wd,g,du,var,1e-6),ref)
    r,se=r_se(np.full(20,.5),np.full(20,1.0),np.repeat(np.arange(5),4));assert abs(r-.5)<1e-12 and se<1e-12
    mk=lambda dl,f='x':[dict(fam=f,pair=f'p{i}',delta=dl+rng.normal()*0.01) for i in range(12)]
    assert delta_stats(mk(.2))['verdict']=='COPY_CLOSER' and delta_stats(mk(-.2))['verdict']=='PARTNERS_CLOSER'
    assert delta_stats(mk(0)+mk(0,'y'))['verdict'] in ('INCONCLUSIVE','COPY_CLOSER','PARTNERS_CLOSER') and delta_stats([])['verdict']=='NO_CELLS'
    z=[dict(fam='x',pair=f'p{i}',delta=float(v)) for i,v in enumerate(rng.normal(0,1,12))];assert delta_stats(z)['verdict']=='INCONCLUSIVE'
    for f in FAM:
        ps=pairs_for(f);assert ps and all(p['task'] in TASK.values() for p in ps)
    assert len(pairs_for('qwen25'))==51 and len(pairs_for('qwen3'))==15
    # end-to-end analyze() on synthetic units: copy == parent (D_copy=0), partners differ -> delta>0
    import tempfile
    sv=pairs_for;Td=Path(tempfile.mkdtemp())
    try:
        pairs_for=lambda fam:[dict(parent=f'L1N{i}',copy=f'L2N{i}',twin=None,task='t') for i in range(8)] if fam=='qwen25' else []
        cl=['x']*20;bl=[i//4 for i in range(20)]
        def un(i,sc):return dict(d=list(rng.normal(.5*sc,.05,20)),a=list(rng.normal(1.0,.05,20)))
        P=dict(cls=cl,blocks=bl,texts_sha256='a',neurons={f'L1N{i}':un(i,1) for i in range(8)},partners={})
        Cc=dict(cls=cl,blocks=bl,texts_sha256='a',neurons={f'L2N{i}':P['neurons'][f'L1N{i}'] for i in range(8)},partners={})
        for i in range(8):
            Cc['partners'][f'L2N{i}|x']=[dict(neuron=f'L2N{100+i*3+k}',cos=.1,norm_ratio=1.0) for k in range(3)]
            for k in range(3):Cc['neurons'][f'L2N{100+i*3+k}']=un(0,rng.uniform(0,2))
        save(Td/'qwen25_t_parent.json',P);save(Td/'qwen25_t_child.json',Cc)
        Dsv=globals()['D'];globals()['D']=Td;R=analyze(Td);globals()['D']=Dsv
        assert R['primary']['n_cells']==8 and all(c['D_copy']<1e-12 for c in R['cells']) and R['primary']['mean']>0,R['primary']
    finally:pairs_for=sv
    print('SELFTEST OK')
def smoke():
    """Tiny real run: Qwen2.5-0.5B is parent AND child, copy == parent neuron -> r_copy == r_parent (D_copy=0), partners measured."""
    from atlas import paper_gen as G
    O=D/'smoke';O.mkdir(exist_ok=True);m='Qwen2.5-0.5B';t='capital';tg=['L20N100','L22N7']
    P=measure(m,'parent',t,tg,{},O/'u_parent.json',per=4);C=measure(m,'child',t,tg,{20:{100},22:{7}},O/'u_child.json',per=4)
    for n in tg:assert np.allclose(P['neurons'][n]['d'],C['neurons'][n]['d'],atol=1e-5) and np.allclose(P['neurons'][n]['a'],C['neurons'][n]['a'],atol=1e-5),n
    assert all(len(v)==K for v in C['partners'].values()),C['partners']
    for k,v in C['partners'].items():
        for q in v:
            am=float(np.mean(np.array(C['neurons'][q['neuron']]['a'])[np.array(C['cls'])==k.split('|')[1]]))
            assert abs(am-q['a_proxy'])<=1e-4*(1+abs(am)),(k,q,am)          # selection-time a == measured direct term
    rows11=G.build_rows(__import__('atlas.stream_redundancy',fromlist=['Shim']).Shim(__import__('transformers').AutoTokenizer.from_pretrained(ROOT/'models'/m)),t,seed=11,per_class=PER)
    rows23=G.build_rows(__import__('atlas.stream_redundancy',fromlist=['Shim']).Shim(__import__('transformers').AutoTokenizer.from_pretrained(ROOT/'models'/m)),t,seed=SEED,per_class=PER)
    ov=len({r['text'] for r in rows11}&{r['text'] for r in rows23})/max(1,len(rows23))
    save(O/'smoke.json',dict(ok=True,partners=C['partners'],text_overlap_seed11_vs_23=ov));print('SMOKE OK, text overlap seed11 vs seed23 =',round(ov,3))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--selftest',action='store_true');ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--run',action='store_true');ap.add_argument('--analyze',action='store_true');ap.add_argument('--unit',nargs=3);a=ap.parse_args()
    if a.unit:os.environ['A3DIR_INPROC']='1';fam,task,role=a.unit;_one(fam,task,role);sys.exit(0)
    if a.selftest:selftest()
    if a.smoke:smoke()
    if a.run:
        assert (D/'FROZEN.json').exists(),'not frozen';run();analyze()
    if a.analyze:print(json.dumps({k:v for k,v in analyze().items() if k!='cells'},indent=1))

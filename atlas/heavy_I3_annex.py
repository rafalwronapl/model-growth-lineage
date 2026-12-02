"""ANEKS I3 (14.11.2026) — datowany dodatek do zamrożonego Testu I3 (Qwen3-14B -> Qwen3-32B), napisany PRZED pierwszym
forwardem 32B i PRZED zamrożeniem prediction.json I3 (I3_predict jeszcze nie biegł w trybie pełnym). Nie zmienia żadnego
pliku I3 (heavy_I3_common/predict/test: hashe z I3_CODE_REVIEW_RESOLVED) ani jego bramki; dodaje trzy WSPÓŁGŁÓWNE odczyty
z recenzji docs/audyty_2026-11-13/RECENZJA_FABLE_wyniki_11-13.md (zal. 1a-1c, 2). Opis i uzasadnienie: docs/ANEKS_I3_2026-11-14.md.

Wejście (wszystko zamrożone wcześniej): I_qwen3/prediction.json (+sha), I_qwen3/test_ckpt.json (marginesy per wiersz z I3_test:
  'pred|<old>' i 'sec|<twin>|twin', 'rand|', 'match|'), I_qwen3/result.json (bramka I3, eff/ctrl_max), atlas 32B kroku A.
  Aneks NIE czyta 'sec|<twin>|twin' z I3_test (bliźniak jest mierzony ponownie jako 'tw|'; zgodność tylko jako sanity L1).
  UWAGA (recenzja H2): efekty bliźniaków są widoczne w I3_test/result.json['secondary'] PO I3_test; prospektywność C wymaga,
  aby I3_ANNEX_REVIEW_RESOLVED powstał PRZED startem pełnego I3_test (zapisywane: twins_prospective; gdy False -> POST HOC).
  Wiersze = TEST wiersze I3 (świeże dla Qwen3: nic z Qwen3-14B/32B nie było na nich mierzone; digest == prediction['rows']).

A. REGUŁA ATLASU (współgłówna).  hitA(p) = |eff| >= 0.25 ORAZ |eff| >= 10*ctrl_max (reguła atlasu v3, ta sama co
   heavy_I3_test 'predictions_atlas_rule') ORAZ sign_ok (recenzja M2; wariant bez znaku opisowo). Pokrycie (recall_primary
   wobec atlasu 32B) raportowane obok (M4). precA = #hitA / n_primary. Baseline: dla_rate = confirmed/candidates niezależnego
   atlasu 32B (krok A). ATLAS_RULE_SUPPORTED gdy precA > dla_rate ORAZ jednostronny Fisher [[hitA, n-hitA],[conf, cand-conf]]
   p < 0.05; n_primary < 6 -> UNDERPOWERED; inaczej ATLAS_RULE_NOT_SUPPORTED.
B. >=5 BLOKÓW (współgłówna wersja bramki).  Komórka predykcji = wiersze eval_cls (albo wszystkie, gdy eval_cls None); ocenialna
   gdy liczba różnych bloków leksykalnych >= MINB=5. Bramka I3 (heavy_I3_test.evaluate, bez zmian) liczona ponownie na
   podzbiorze predykcji ocenialnych -> verdict_min5. verdict_robust = słabszy wg porządku I_NOT_SUPPORTED < UNDERPOWERED < I_SUPPORTED
   (M1): I_SUPPORTED w artykule tylko gdy oba I_SUPPORTED;
   predykcje z <5 blokami raportowane opisowo.
C. BLIŹNIAKI (współgłówna hipoteza, prospektywna).  Bliźniak = cl, cn+17408 (tylko cn < 8192). Na wierszach komórki:
   D = s*(d_twin - d_old) per wiersz, CI95 bootstrap bloków (2000, seed 0). TWIN>OLD gdy CI95(D)>0, OLD>TWIN gdy <0, inaczej TIE.
   Kontrole DOPASOWANE bliźniaków (nowy przebieg ablacji na 32B, wybór wyłącznie z wag, przed pomiarem): 4 neurony tej samej
   warstwy o najbliższym |log ||w_down||| do bliźniaka, z wyłączeniem wszystkich predykcji, bliźniaków, kontroli I3 i ich bliźniaków.
   thr_twin = p95 |średniej d| tych 4 kontroli w komórce.  carries2(x) = CI95(d_x) wyklucza 0 ORAZ |mean d_x| > thr_twin.
   twin_carries = carries2(twin) ORAZ s*mean d_twin > 0.
   Null: NRP=2 losowi rodzice na komórkę: m < 8192 z warstwy cl (seed sha('I3-annex-rp',task,cl,parent)), m różne od wszystkich
   użytych indeksów i ich bliźniaków; mierzony bliźniak m+17408; fake_carry = carries2(bliźniak losowego rodzica) przy progu
   z kontroli dopasowanych do TEGO bliźniaka (4 kontrole, ta sama reguła).
   Werdykt (pierwsza pasująca): n_eval (komórki z >=5 blokami i bliźniakiem) < 6 -> INCONCLUSIVE;
     TAKEOVER_COMMON: #(TWIN>OLD i twin_carries) >= max(2, ceil(0.25*n_eval)) ORAZ Fisher jednostronny carries2 prawdziwych
       bliźniaków > fake_carry (p<0.05);
     OLD_DOMINATES: #(OLD>TWIN) >= ceil(2/3*n_eval) ORAZ #(TWIN>OLD) <= 1;  MIXED: pozostałe.
   Opisowo (M5): liczba przejęć materialnych = TWIN>OLD i twin_carries i |d_twin| >= 0.25*|parent_effect|.
   Komórki z <5 blokami pomijane już przy wyborze wariantów (M7).
   PROGNOZA (zamrożona 14.11, z post hoc Qwen2.5: bliźniak > stara w ~1/3 komórek): TAKEOVER_COMMON.
   INCONCLUSIVE = brak rozstrzygnięcia (prediction_holds=None), NIE negatywna replikacja (H1).
   MIXED albo OLD_DOMINATES = prognoza nietrafiona (raportować jako negatywną replikację wzorca z Qwen2.5).
Bramka startu: pełny bieg wymaga analysis/audyt_20261110_claude/I3_ANNEX_REVIEW_RESOLVED zawierającego sha256 tego pliku
  i sha256 docs/ANEKS_I3_2026-11-14.md, oraz I_qwen3/result.json (I3_test zakończony) z tym samym prediction_sha256.
Zasoby: jak I3_test krok B (jeden przebieg strumieniowy 32B, BELOW_NORMAL, 2 wątki), ~15 wariantów na ocenialną komórkę z bliźniakiem; ~1-3 h, RAM ~11-12 GB -> sam na maszynie, >=13 GB wolne (M6).
Smoke: SMOKE=1 TODO_SMOKE=8 I_SMOKE_SMALL=1 (Qwen3-1.7B-Base; 'bliźniak' = cn+ff/2 tylko dla hydrauliki) ; --selftest: bez modelu.
Wynik: I_qwen3[_smoke]/annex/result.json (+ RESULT.md).
"""
import sys,os,math,json,time,hashlib
from pathlib import Path
import numpy as np
from atlas.heavy_common import ROOT,SMOKE,save,load,log
from atlas import heavy_I3_common as IC
SELF_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
DOC=ROOT/'docs'/'ANEKS_I3_2026-11-14.md'
REVIEW=ROOT/'analysis'/'audyt_20261110_claude'/'I3_ANNEX_REVIEW_RESOLVED'
MINB=5 if not IC.SMALL else 2;NMT=4;NRP=2;ATLAS_ABS=0.25;ATLAS_X=10
def NL(nm):l,n=nm[1:].split('N');return int(l),int(n)
def boot_ci(x,blocks,B=2000,seed=0):
    rng=np.random.default_rng(seed);x=np.asarray(x,float);bl=np.asarray(blocks);ub=np.unique(bl);idx={b:np.where(bl==b)[0] for b in ub}
    s=[np.mean(np.concatenate([x[idx[b]] for b in rng.choice(ub,len(ub))])) for _ in range(B)];return [float(np.percentile(s,2.5)),float(np.percentile(s,97.5))]
def fisher_greater(a,na,b,nb):
    K=a+b;N=na+nb;den=math.comb(N,na)
    return float(sum(math.comb(K,x)*math.comb(N-K,na-x) for x in range(a,min(K,na)+1))/den) if na and nb else 1.0
def twin_of(cn,ff):
    if IC.SMALL:return cn+ff//2 if cn<ff//2 else None
    return IC.twin(cn)
def atlas_rule(primary,A32):
    n=len(primary);h=sum(bool(x['sign_ok'] and abs(x['eff'])>=ATLAS_ABS and abs(x['eff'])>=ATLAS_X*x['ctrl_max']) for x in primary)
    h_nosign=sum(bool(abs(x['eff'])>=ATLAS_ABS and abs(x['eff'])>=ATLAS_X*x['ctrl_max']) for x in primary)
    cand=sum(len(v) for v in A32['candidates'].values());conf=sum(1 for v in A32['results'].values() if v['confirmed'])
    prec=h/n if n else 0.0;dr=conf/cand if cand else 0.0;p=fisher_greater(h,n,conf,cand)
    v='UNDERPOWERED' if n<6 else ('ATLAS_RULE_SUPPORTED' if prec>dr and p<0.05 else 'ATLAS_RULE_NOT_SUPPORTED')
    return dict(n_primary=n,hits=h,hits_nosign_descriptive=h_nosign,precision=prec,dla_confirmed=conf,dla_candidates=cand,dla_rate=dr,fisher_p=p,verdict=v)
def cell_rows(test,task,cls):return [i for i,r in enumerate(test) if r['task']==task and (cls is None or r['cls']==cls)]
def twin_verdict(cells):
    ev=[c for c in cells if c['evaluable']];n=len(ev)
    nto=sum(c['cmp']=='TWIN>OLD' and c['twin_carries'] for c in ev);ntw=sum(c['cmp']=='TWIN>OLD' for c in ev);nold=sum(c['cmp']=='OLD>TWIN' for c in ev)
    a=sum(c['twin_carries2'] for c in ev);b=sum(r['fake_carry'] for c in ev for r in c['rand_parents']);nb=sum(len(c['rand_parents']) for c in ev)
    pf=fisher_greater(a,n,b,nb) if n else None
    if n<6:v='INCONCLUSIVE'
    elif nto>=max(2,math.ceil(0.25*n)) and pf<0.05:v='TAKEOVER_COMMON'
    elif nold>=math.ceil(2/3*n) and ntw<=1:v='OLD_DOMINATES'
    else:v='MIXED'
    return v,dict(n_eval=n,twin_gt_old=ntw,twin_gt_old_and_carries=nto,old_gt_twin=nold,ties=n-ntw-nold,real_carries2=a,fake_carries=b,fake_n=nb,fisher_p=pf)
def judge_cell(d_old,d_twin,ctrl_twin,rp,blocks,s):
    """d_*: per-row deltas (np arrays, cell rows); ctrl_twin: list of arrays; rp: list of (d_rtwin, [ctrl arrays])."""
    nb=len(set(blocks));rec=dict(n_rows=len(d_old),n_blocks=nb,d_old=float(d_old.mean()),d_twin=float(d_twin.mean()),evaluable=nb>=MINB)
    if not rec['evaluable']:rec['cmp']='NOT_EVALUABLE';return rec
    def thr(C):return float(np.percentile([abs(c.mean()) for c in C],95))
    def carries2(x,C):ci=boot_ci(x,blocks);t=thr(C);return bool((ci[0]>0 or ci[1]<0) and abs(x.mean())>t),ci,t
    D=s*(d_twin-d_old);ci=boot_ci(D,blocks);c2,cit,th=carries2(d_twin,ctrl_twin)
    rec.update(D=float(D.mean()),D_ci=ci,twin_ci=cit,thr_twin=th,twin_carries2=c2,twin_carries=bool(c2 and s*d_twin.mean()>0),
               cmp='TWIN>OLD' if ci[0]>0 else 'OLD>TWIN' if ci[1]<0 else 'TIE',rand_parents=[])
    for x,C in rp:f,cr,t=carries2(x,C);rec['rand_parents'].append(dict(d=float(x.mean()),ci=cr,thr=t,fake_carry=f))
    return rec
ORD={'I_NOT_SUPPORTED':0,'UNDERPOWERED':1,'I_SUPPORTED':2}
def robust(a,b):return min(a,b,key=lambda v:ORD.get(v.split(' ')[0],0))
def holds(v,prospective):return None if (v.startswith('INCONCLUSIVE') or not prospective) else (v=='TAKEOVER_COMMON')
def selftest():
    rng=np.random.default_rng(5);bl=np.repeat(np.arange(8),4);z=lambda m:rng.normal(m,0.05,32)
    c=judge_cell(z(0.0),z(1.0),[z(0) for _ in range(4)],[(z(0),[z(0) for _ in range(4)])]*2,bl,1)
    assert c['cmp']=='TWIN>OLD' and c['twin_carries'] and not any(r['fake_carry'] for r in c['rand_parents']),c
    c2=judge_cell(z(-1.0),z(0.0),[z(0) for _ in range(4)],[(z(0),[z(0) for _ in range(4)])],bl,-1)
    assert c2['cmp']=='OLD>TWIN' and not c2['twin_carries'],c2
    assert judge_cell(z(0),z(1),[z(0)]*4,[],np.zeros(32),1)['cmp']=='NOT_EVALUABLE'
    v,_=twin_verdict([c]*6);assert v=='TAKEOVER_COMMON',v
    v,_=twin_verdict([c2]*6);assert v=='OLD_DOMINATES',v
    v,_=twin_verdict([c]*5);assert v=='INCONCLUSIVE'
    A={'candidates':{'a':list(range(100))},'results':{str(i):dict(confirmed=i<20) for i in range(100)}}
    pr=[dict(eff=0.5,ctrl_max=0.01,sign_ok=True)]*7+[dict(eff=0.1,ctrl_max=0.05,sign_ok=True)]*3
    assert robust('I_SUPPORTED','UNDERPOWERED')=='UNDERPOWERED' and robust('I_NOT_SUPPORTED','I_SUPPORTED')=='I_NOT_SUPPORTED'
    assert holds('INCONCLUSIVE',True) is None and holds('MIXED',True) is False and holds('TAKEOVER_COMMON',False) is None
    r=atlas_rule(pr,A);assert r['hits']==7 and r['verdict']=='ATLAS_RULE_SUPPORTED',r
    assert fisher_greater(3,3,0,3)<0.06
    print('SELFTEST OK')
def main():
    if '--selftest' in sys.argv:selftest();return
    IC.lowprio(2);O=IC.O;A=O/'annex';A.mkdir(exist_ok=True)
    from atlas import heavy_I3_test as T
    P,psha=T.load_prediction()
    if not SMOKE:
        rv=REVIEW.read_text() if REVIEW.exists() else ''
        dsha=hashlib.sha256(DOC.read_bytes()).hexdigest() if DOC.exists() else 'nodoc'
        if SELF_SHA not in rv or dsha not in rv:raise SystemExit(f'REFUSE: full run requires {REVIEW} with sha256 of this file and of {DOC.name}')
    RES=load(O/'result.json',None)
    if not RES or RES.get('prediction_sha256')!=psha:raise SystemExit('REFUSE: I3_test result.json missing or for another prediction')
    TC=load(O/'test_ckpt.json');M=TC['steps']['ablation']['margins'];R={tuple(k.split('||')):{int(i):v for i,v in d.items()} for k,d in M.items()}
    OUT=load(A/'result.json',None) or dict(item='I3_annex',script_sha256=SELF_SHA,prediction_sha256=psha)
    if OUT.get('script_sha256')!=SELF_SHA:raise SystemExit('REFUSE: annex script changed since its run started')
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim,Weights
    sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/IC.CHILD));fit,test,info=IC.rows(sh)
    if IC.rows_digest(fit,test)!=P['rows']['digest']:raise SystemExit('REFUSE: rebuilt rows differ from the frozen digest')
    A32f=O/(f'{IC.CHILD}_atlasI_child.json' if IC.SMALL else f'{IC.CHILD}_atlasI.json');A32=load(A32f)
    # ---- A. atlas rule
    if IC.sha_file(A32f)!=load(O/'test_ckpt.json')['steps']['atlas32']['sha256']:raise SystemExit('REFUSE: 32B atlas file changed (L2)')
    OUT['atlas_rule']=atlas_rule(RES['primary'],A32);OUT['atlas_rule']['recall']=RES['summary'].get('recall')
    rv=REVIEW.stat().st_mtime if REVIEW.exists() else None;tc=(O/'test_ckpt.json').stat().st_mtime
    OUT['review_marker_mtime']=rv;OUT['test_ckpt_mtime']=tc;OUT['twins_prospective']=bool(rv is not None and rv<tc)
    # ---- B. >=5 blocks
    def nblk(p):return len({test[i]['block'] for i in cell_rows(test,p['task'],p.get('eval_cls'))})
    ok=[p for p in P['predictions'] if nblk(p)>=MINB];P5=dict(P,predictions=ok)
    if len(ok)<len(P['predictions']):
        r5=T.evaluate(P5,R,test,A32,dict(ablation_seconds=None,n_variants=None)) if ok else dict(gate=dict(verdict='UNDERPOWERED'),summary={})
    else:r5=dict(gate=RES['gate'],summary=RES['summary'])
    OUT['min5blocks']=dict(n_evaluable=len(ok),n_primary=len(P['predictions']),excluded=[(p['task'],p['child'],p.get('eval_cls'),nblk(p)) for p in P['predictions'] if p not in ok],
                           verdict_full=RES['gate']['verdict'],verdict_min5=r5['gate']['verdict'],verdict_robust=robust(RES['gate']['verdict'],r5['gate']['verdict']),
                           gate_min5=r5['gate'],summary_min5=r5['summary'])
    save(A/'result.json',OUT)
    # ---- C. twins: frozen variant selection from weights (no forwards), then one ablation pass
    Wc=Weights(ROOT/'models'/IC.CHILD)
    if 'variants' not in OUT:
        used={}
        for p in P['predictions']:
            c=P['controls'][f"{p['task']}|{p['child']}"];us=used.setdefault(p['cl'],set());us.add(p['cn'])
            for x in c['matched']+c['position']:
                l,n=NL(x);used.setdefault(l,set()).add(n)
        for k,cs in P['random_cells'].items():
            for x in cs:l,n=NL(x);used.setdefault(l,set()).add(n)
        for s in P['secondary']:used.setdefault(s['cl'],set()).add(s['cn'])
        cells={};WN={}
        for p in P['predictions']:
            cl=p['cl']
            if nblk(p)<MINB:continue   # M7
            if cl not in WN:
                d=Wc.get(f'model.layers.{cl}.mlp.down_proj.weight');WN[cl]=d.norm(dim=0).float().numpy();del d
            wn=WN[cl];ff=len(wn);tw=twin_of(p['cn'],ff)
            if tw is None:continue
            ex=set(used.get(cl,set()))|{tw};ex|={twin_of(u,ff) for u in list(ex) if u<ff and twin_of(u,ff) is not None}
            def matched(t,ex):
                dist=np.abs(np.log(wn/wn[t]));dist[list(ex)]=np.inf;return [int(j) for j in np.argsort(dist)[:NMT]]
            mt=matched(tw,ex);ex|=set(mt)
            half=ff//2 if IC.SMALL else IC.FF_CHILD-IC.FF_PARENT
            rg=np.random.default_rng(int(IC.sha_obj(['I3-annex-rp',p['task'],cl,p['parent']])[:8],16));rp=[]
            while len(rp)<NRP:
                m=int(rg.integers(half));rt=twin_of(m,ff)
                if m in ex or rt is None or rt in ex:continue
                ex|={m,rt};rm=matched(rt,ex);ex|=set(rm);rp.append(dict(twin=f'L{cl}N{rt}',matched=[f'L{cl}N{j}' for j in rm]))
            used.setdefault(cl,set()).update(ex)
            cells[f"{p['task']}|{p['child']}"]=dict(task=p['task'],old=p['child'],twin=f'L{cl}N{tw}',sign=p['sign'],eval_cls=p.get('eval_cls'),
                                                   parent_effect=p.get('parent_effect'),matched_twin=[f'L{cl}N{j}' for j in mt],rand_parents=rp)
        OUT['variants']=cells;OUT['variants_sha256']=IC.sha_obj(cells);save(A/'result.json',OUT);log('annex variants frozen',len(cells),OUT['variants_sha256'])
    cells=OUT['variants'];V=[]
    for k,c in cells.items():
        V.append((c['task'],'tw|'+c['twin'],{NL(c['twin'])[0]:[NL(c['twin'])[1]]}))
        for x in c['matched_twin']+[y for r in c['rand_parents'] for y in [r['twin']]+r['matched']]:V.append((c['task'],'ax|'+x,{NL(x)[0]:[NL(x)[1]]}))
    seen=set();V=[v for v in V if not ((v[0],v[1]) in seen or seen.add((v[0],v[1])))]
    if not V:
        OUT['twins']=dict(verdict='INCONCLUSIVE (no twins)',prediction='TAKEOVER_COMMON',prediction_holds=None)
        OUT['finished']=time.strftime('%Y-%m-%d %H:%M:%S');save(A/'result.json',OUT)
        (A/'RESULT.md').write_text('# Aneks I3: brak ocenialnych blizniakow - prognoza NIEROZSTRZYGNIETA'+chr(10),encoding='utf-8');return
    if 'margins' not in OUT:
        S=T.SQ3.install().Streamer(ROOT/'models'/IC.CHILD)
        sig=dict(psha=psha,annex=OUT['variants_sha256'],n=len(V))
        Rn,sec=T.ablate(S,test,V,A/'annex_ablation.partial.pt',sig,int(os.environ.get('STREAM_CHUNK_ROWS','96')));del S
        OUT['margins']={f'{t}||{lab}':{str(i):v for i,v in d.items()} for (t,lab),d in Rn.items()};OUT['ablation_seconds']=sec;save(A/'result.json',OUT)
        (A/'annex_ablation.partial.pt').unlink(missing_ok=True)
    Rn={tuple(k.split('||')):{int(i):v for i,v in d.items()} for k,d in OUT['margins'].items()}
    def dd(src,t,lab,idx):b=src[(t,'base')];v=src[(t,lab)];return np.array([v[i]-b[i] for i in idx])
    recs=[]
    for k,c in cells.items():
        idx=cell_rows(test,c['task'],c['eval_cls']);blocks=[test[i]['block'] for i in idx]
        d_old=dd(R,c['task'],'pred|'+c['old'],idx);d_tw=dd(Rn,c['task'],'tw|'+c['twin'],idx)
        Ct=[dd(Rn,c['task'],'ax|'+x,idx) for x in c['matched_twin']]
        rp=[(dd(Rn,c['task'],'ax|'+r['twin'],idx),[dd(Rn,c['task'],'ax|'+x,idx) for x in r['matched']]) for r in c['rand_parents']]
        rec=dict(cell=k,old=c['old'],twin=c['twin'],eval_cls=c['eval_cls'],**judge_cell(d_old,d_tw,Ct,rp,blocks,c['sign']))
        pe=c.get('parent_effect');rec['material_takeover']=bool(rec.get('cmp')=='TWIN>OLD' and rec.get('twin_carries') and pe is not None and abs(rec['d_twin'])>=0.25*abs(pe))
        sk=(c['task'],'sec|'+c['twin']+'|twin')
        if sk in R:rec['sanity_sec_twin_mean']=float(dd(R,c['task'],sk[1],idx).mean())   # L1 (only a check)
        recs.append(rec)
    v,sm=twin_verdict(recs);sm['material_takeovers_descriptive']=sum(r.get('material_takeover',False) for r in recs)
    ph=holds(v,OUT['twins_prospective'])
    if not OUT['twins_prospective']:v=v+' (POST HOC: marker aneksu po starcie I3_test)'
    OUT['twins']=dict(cells=recs,summary=sm,verdict=v,prediction='TAKEOVER_COMMON',prediction_holds=ph)
    OUT['finished']=time.strftime('%Y-%m-%d %H:%M:%S');save(A/'result.json',OUT)
    md=[f"# Aneks I3 (14.11) {'(SMOKE)' if SMOKE else ''}",f"prediction sha256 `{psha}`; annex sha256 `{SELF_SHA}`",'',
        f"A. reguła atlasu: {OUT['atlas_rule']}",f"B. >=5 bloków: pełny {OUT['min5blocks']['verdict_full']} / min5 {OUT['min5blocks']['verdict_min5']} / obowiązuje {OUT['min5blocks']['verdict_robust']} "
        f"({OUT['min5blocks']['n_evaluable']}/{OUT['min5blocks']['n_primary']} ocenialnych)",f"C. bliźniaki: {v} {sm}; prognoza TAKEOVER_COMMON -> {'NIEROZSTRZYGNIĘTA' if ph is None else 'TRAFIONA' if ph else 'NIETRAFIONA'}"]
    (A/'RESULT.md').write_text('\n'.join(md)+'\n',encoding='utf-8');log('ANNEX',v,sm)
if __name__=='__main__':main()

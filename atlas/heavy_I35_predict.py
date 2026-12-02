"""TEST I35, etap PROGNOZA (SZKIC 2026-11-16; docs/PREREG_I35_qwen35_2026-11-16_SZKIC.md). 0 forwardów 27B.

Kolejność (każdy krok w Ckpt predict_ckpt.json, wznawialny):
 0. Bramki: pełny bieg wymaga analysis/audyt_20261116_claude/I35_CODE_REVIEW_RESOLVED z sha256 wszystkich plików
    heavy_I35_common.CODE_FILES; STOP (S5), jeśli istnieje jakikolwiek dowód forwardu 27B (heavy_I35_common.child_forward_evidence);
    prediction.json już istnieje -> tylko weryfikacja sha i wyjście (nigdy nie nadpisywany).
 1. S0 mapa: heavy_I35_common.map_status() == MAP_CONFIRMED (para 'post' -> lineage_post.json z heavy_I35_lineage).
 2. S1 ekspozycja (heavy_I35_common.exposure_report).
 3. Wiersze (tokenizer rodzica) -> digest.
 4. Atlas rodzica 9B: atlas.stream_atlas.main BEZ ZMIAN (K=4, 5 kontroli, 48 FIT + 48 TEST, hash, bateria 3) ze streamerem
    Qwen3.5 (stream_qwen35.install -> SAStreamer). PODPROCES (--stage atlas), przed startem wait_ram(I35_RAM_ATLAS=10 GB).
 5. Reguła predykcji: neuron 9B POTWIERDZONY (reguła atlasu) na zadaniu t -> dla każdej kopii z mapy ten sam indeks;
    gałąź per-klasa -> eval_cls (jak I3 H1); znak = znak efektu 9B. Komórka = (t, eval_cls|ALL); ocenialna gdy >= 5 bloków TEST.
    S2: < 6 ocenialnych komórek -> predykcja zamrożona z verdict UNDERPOWERED_S2 (test nie uruchamia 27B).
 6. Wagi (bez forwardów): cos gate/up/down + z wobec 200 losowych indeksów tej samej warstwy dziecka dla każdej kopii; slot H1 =
    max cos(down) (select_slot). Kontrole z wag (seed): losowe 10 / (zadanie, warstwa dziecka) dla każdej warstwy z kopią H1/H2;
    pozycyjne (slot H1 -1/+1, a dla L8-23 także ten sam indeks w warstwie spoza mapy: +-8); dopasowane normą 4 / predykcję;
    pula 'wysoki cos bez funkcji': indeksy m tej samej warstwy rodzica, nie-kandydaci atlasu zadania, |cos_down(m) - cos_down(pred)|
    <= 0.05 w tym samym slocie (warstwie dziecka), kolejność z seeda, 12 na predykcję.
 7. Weryfikacja puli w 9B (PODPROCES --stage hcverify, forwardy tylko 9B, wiersze TEST komórki): przyjęte pierwsze 2 z puli z
    |średni efekt w KAŻDYM bloku| < 0.05 logita (i ogółem) -> kontrole hc (ten sam indeks w slocie H1).
 8. Zamrożenie: prediction.json + prediction.sha256 (sha kanoniczne: JSON bez pola sha256, sort_keys) + hashe kodu.
Smoke: SMOKE=1 [TODO_SMOKE=8] [I35_SMOKE_TASKS=2] (I35_SMALL=1: syntetyczne modele; bez trafień w atlasie -> 2 najsilniejszych
kandydatów na zadanie 'smoke_forced'). Selftest bez modeli: --selftest.
"""
import sys,os,re,json,time
from pathlib import Path
import numpy as np,torch
from atlas import heavy_I35_common as IC
from atlas.heavy_I35_common import ROOT,SMOKE,SMALL,log,load,save
CODE_REVIEW=ROOT/'analysis'/'audyt_20261116_claude'/'I35_CODE_REVIEW_RESOLVED'
RAM_ATLAS=float(os.environ.get('I35_RAM_ATLAS','1' if SMALL else '10'))
RAM_HC=float(os.environ.get('I35_RAM_HC','1' if SMALL else '6'))
GUARD_MIN_FREE=float(os.environ.get('I35_GUARD_MIN_FREE','0.3' if SMALL else '2.0'))   # M-2
TAG='_atlasI35'
CRITERIA=dict(
 effect='zmiana marginesu log p(pos)-log p(neg), zero wejścia down_proj na ostatnim tokenie, wiersze TEST zadania (eval_cls: tylko wiersze tej klasy)',
 unit_bootstrap='blok leksykalny r["block"] baterii v3; B=2000, seed 0',
 hit=('predykcja p TRAFIONA wtw (a) sign(eff_p)==znak przewidziany, (b) jednostronne p bootstrapu bloków dla s*(eff_p - średnia 10 kontroli '
      'losowych komórki (zadanie, warstwa dziecka)) po Holmie w rodzinie pierwszorzędnej < 0.05, (c) |eff_p| > max |eff| kontroli losowych, '
      f'(d) |eff_p| >= {IC.ABS_THR} logita (próg absolutny, NOWE)'),
 control_hit_rate=('ta sama reguła (a-d) dla kontroli: replika r = r-ta kontrola każdej predykcji, znak predykcji, Holm o rozmiarze rodziny; '
      'losowe z pulą leave-one-out; rodziny: losowe, pozycyjne, dopasowane normą, wysoki-cos-bez-funkcji (hc)'),
 cell=('jednostka niezależności = komórka (zadanie x eval_cls|ALL); komórka trafiona wtw >= 50% jej predykcji H1 trafionych; '
       f'ocenialna wtw >= {IC.MINB} bloków leksykalnych w jej wierszach TEST'),
 primary_gate=(f'I35_SUPPORTED wtw n_komórek >= {IC.MIN_CELLS} i >= {IC.MIN_TASKS} zadania; odsetek trafionych komórek >= 0.5; precyzja predykcji > '
      'odsetka trafień każdej rodziny kontroli (losowe, pozycyjne, dopasowane, hc); Fisher jednostronny (predykcje) p<0.05 wobec losowych i wobec hc. '
      'COPY_NOT_FUNCTION: wszystko poza warunkami hc spełnione. UNDERPOWERED: za mało komórek/zadań. Inaczej I35_NOT_SUPPORTED. '
      'Liczone na wszystkich komórkach i na ocenialnych (>=5 bloków); obowiązuje słabszy (porządek NOT_SUPPORTED < COPY_NOT_FUNCTION < UNDERPOWERED < SUPPORTED)'),
 far='ta sama bramka tylko na zadaniach FAR = werdykt współgłówny verdict_far',
 atlas_rule=f'współgłówna miara: |eff| >= {IC.ATLAS_ABS} i >= {IC.ATLAS_X}x max kontroli losowych i zgodny znak; raportowana obok precyzji',
 H2=('każda kopia L8-23 osobno (offset 0/16/32), reguła trafienia (a-d) z Holmem w rodzinie H2; tercyle cos(down) wszystkich kopii H2, '
     'Cochran-Armitage jednostronny (trend rosnący) p<0.05 -> GRADIENT_COS, inaczej NO_GRADIENT; < 6 kopii -> UNDERPOWERED. Prognoza: +32 > +16 > 0'),
 H3='opisowo: suma efektów pojedynczych kopii vs ablacja łączna trzech kopii; kontrola: 3 losowe neurony z tych samych warstw',
 H4='opisowo: bliźniak szerokości n+12288 (n<5120) w slocie H1, reguła trafienia bez Holma',
 underpowered_S2='< 6 ocenialnych komórek w atlasie 9B -> UNDERPOWERED bez forwardu 27B; zadań nie dokładamy post hoc',
)
def pair_rule_ok(pair,post_lineage):
    """N-1 (reguła pary M-7): para 'base' dozwolona tylko gdy lineage_post istnieje i NIE ma MAP_CONFIRMED."""
    if pair!='base':return True,''
    if post_lineage is None:return False,'brak I35/lineage_post.json (najpierw heavy_I35_lineage dla pary post)'
    if post_lineage.get('verdict')=='MAP_CONFIRMED':return False,'lineage_post ma MAP_CONFIRMED -> para pierwszorzędna to post (M-7)'
    return True,''
def NL(nm):l,n=map(int,re.match(r'L(\d+)N(\d+)$',nm).groups());return l,n
def pref(W):
    for p in ('model.language_model.','model.'):
        if p+'layers.0.mlp.gate_proj.weight' in W.keys:return p
    raise KeyError('prefix')
def mlp_w(W,l):
    p=pref(W)+f'layers.{l}.mlp.';return W.get(p+'gate_proj.weight'),W.get(p+'up_proj.weight'),W.get(p+'down_proj.weight')
def cosv(a,B):return (B@a)/(B.norm(dim=-1)*a.norm()+1e-12)
def colcos(Dp,Dc):
    """cos kolumna-kolumna (ten sam indeks) dla wszystkich n < ff_rodzica; d obcięte do min."""
    d=min(Dp.shape[0],Dc.shape[0]);a=Dp[:d];b=Dc[:d,:Dp.shape[1]]
    return ((a*b).sum(0)/(a.norm(dim=0)*b.norm(dim=0)+1e-12))
# ------------------------------------------------------------------ reguła predykcji (czysta funkcja, testowana w selftest)
def parse_atlas(a,force=False):
    conf=[];cands=[]
    for k,v in a['results'].items():
        t,nm,src=k.split('|');l,n=NL(nm)
        pooled=bool(abs(v['effect'])>=0.25 and abs(v['effect'])>=10*v['ctrl_max'] and v['sign_agree']>=0.8)
        bc=v.get('by_class',{});dc=None if pooled or not bc else max(bc,key=lambda c:abs(bc[c]))
        eff=v['effect'] if dc is None else bc[dc]
        rec=dict(task=t,parent=nm,src=src,l=l,n=n,effect=eff,eval_cls=dc,pooled_effect=v['effect'],sign_agree=v['sign_agree'],ctrl_max=v['ctrl_max'],confirmed=bool(v['confirmed']),smoke_forced=False)
        (conf if v['confirmed'] else cands).append(rec)
    if force:
        for t in sorted({c['task'] for c in cands}):
            if any(c['task']==t for c in conf):continue
            top=sorted([c for c in cands if c['task']==t],key=lambda c:-abs(c['pooled_effect']))[:2]
            for c in top:c.update(smoke_forced=True,eval_cls=None,effect=c['pooled_effect']);conf.append(c);cands.remove(c)
    # dedup (task, l, n): ten sam neuron z dwóch źródeł (dla/con)
    seen=set();conf=[c for c in conf if not ((c['task'],c['l'],c['n']) in seen or seen.add((c['task'],c['l'],c['n'])))]
    return conf,cands
def make_predictions(conf,test):
    preds=[]
    for c in conf:
        s=1 if c['effect']>0 else -1;nb=IC.n_blocks(test,c['task'],c['eval_cls'])
        preds.append(dict(task=c['task'],near_far='near' if c['task'] in IC.HELDOUT_NEAR else 'far',parent=c['parent'],pl=c['l'],cn=c['n'],
                          parent_effect=c['effect'],parent_src=c['src'],eval_cls=c['eval_cls'],cell=IC.cell_key(c['task'],c['eval_cls']),
                          n_blocks=nb,evaluable=bool(nb>=IC.MINB),sign=s,slots=[dict(cl=cl,offset=cl-c['l']) for cl in IC.child_layers(c['l'])],
                          smoke_forced=c.get('smoke_forced',False)))
    return preds
def cells_summary(preds):
    ce={}
    for p in preds:ce.setdefault(p['cell'],dict(task=p['task'],evaluable=p['evaluable'],n_blocks=p['n_blocks'],n=0));ce[p['cell']]['n']+=1
    ev=[k for k,v in ce.items() if v['evaluable']]
    return dict(cells=ce,n_cells=len(ce),n_eval_cells=len(ev),n_eval_tasks=len({ce[k]['task'] for k in ev}))
def slot_spacing():
    sp=[b-a for cs in IC.DEPTH_MAP.values() if len(cs)>1 for a,b in zip(cs,cs[1:])];return min(sp) if sp else 0
def controls_for_layer(preds_cl,cl,ffc,wn,allidx,NLc,rng_seed_obj):
    """kontrole pozycyjne i dopasowane dla predykcji H1 w warstwie dziecka cl (czysta funkcja). wn: ||w_down|| kolumn (ffc,)."""
    out={}
    for p in preds_cl:
        n=p['cn'];ex=set(allidx.get(cl,set()))|{n};tw=IC.twin(n)
        if tw is not None:ex.add(tw)
        dist=np.abs(np.log(wn/float(wn[n])));dist[list(ex)]=np.inf;dist[IC.FF_PARENT:]=np.inf   # L-3: bez bliźniaków szerokości
        match=[int(j) for j in np.argsort(dist,kind='stable')[:IC.N_MATCH]]
        pos=[x for x in (cl-1,cl+1) if 0<=x<NLc]
        if len(IC.child_layers(p['pl']))>1:
            h=slot_spacing()//2;x=cl+h if (cl+h<NLc and cl+h not in IC.child_layers(p['pl'])) else cl-h
            if 0<=x<NLc and x not in IC.child_layers(p['pl']):pos.append(x)
        out[f"{p['task']}|L{cl}N{n}"]=dict(matched=[f'L{cl}N{j}' for j in match],position=[f'L{x}N{n}' for x in pos])
    return out
def hc_pool(cosvec,p,cos_pred,excl,seed_obj):
    """pula 'wysoki cos bez funkcji': indeksy m (m<ff_rodzica, m!=n, m poza excl) z |cos(m)-cos_pred|<=0.05, kolejność z seeda."""
    m=np.where(np.abs(cosvec-cos_pred)<=IC.HC_COS_TOL)[0];m=np.array([int(x) for x in m if int(x)!=p['cn'] and int(x) not in excl],dtype=int)
    rg=np.random.default_rng(int(IC.sha_obj(seed_obj)[:8],16));rg.shuffle(m);return [int(x) for x in m[:IC.HC_POOL]]
def hc_accept(eff_rows,blocks):
    """|średni efekt| w każdym bloku i ogółem < HC_EFF_MAX."""
    e=np.asarray(eff_rows);b=np.asarray(blocks)
    return bool(abs(e.mean())<IC.HC_EFF_MAX and all(abs(e[b==u].mean())<IC.HC_EFF_MAX for u in np.unique(b)))
# ------------------------------------------------------------------ etapy w podprocesach
def stage_atlas():
    IC.lowprio(2);from atlas.stream_qwen35 import install
    SA=install();SA.CONTRAST=dict(IC.HELD_CONTRAST);SA.OUT=IC.O
    IC.require_models_link(IC.PARENT)
    SA.main(IC.PARENT,str(IC.K),str(IC.N_CTRL_ATLAS),str(IC.PER_TASK),TAG,'hash','3')
def stage_hcverify():
    IC.lowprio(2);from atlas.todo_common import Ckpt
    from atlas.stream_qwen35 import Stream35,run_variants,Pause
    ck=Ckpt(IC.O/'predict_ckpt.json',meta=meta());W=ck.data['steps']['weights'];pool=W['hc_pool']
    sh=IC.tokenizer_shim(IC.PARENT);fit,test,_=IC.rows(sh)
    assert IC.rows_digest(fit,test)==ck.data['steps']['rows']['digest'],'rows changed'
    V=[];seen=set()
    for key,lst in pool.items():
        t=key.split('|')[0];pl=int(lst['parent_layer'])
        for m in lst['pool']:
            lab=f'hc|L{pl}N{m}'
            if (t,lab) not in seen:seen.add((t,lab));V.append((t,lab,{pl:[m]}))
    S=Stream35(IC.model_dir(IC.PARENT))
    try:R=run_variants(S,test,V,ck=IC.O/'hcverify.partial.pt',sig=IC.sha_obj([(a,b) for a,b,_ in V]),ck_every=4,guard=IC.ram_guard(GUARD_MIN_FREE,IC.stage_swap_base()),log=log)
    except Pause as e:log('PAUSE',e);sys.exit(IC.EX_PAUSE)
    ck.put('hcverify',dict(n_variants=len(V),margins={f'{t}||{lab}':{str(i):v for i,v in d.items()} for (t,lab),d in R.items()}))
def meta():
    return dict(parent=IC.PARENT,child=IC.CHILD,pair=IC.PAIR,heldout=IC.HELDOUT,per_task=IC.PER_TASK,K=IC.K,smoke=SMOKE,small=SMALL,spec=IC.MAP_SPEC)
# ------------------------------------------------------------------ main
def main():
    if '--stage' in sys.argv:
        st=sys.argv[sys.argv.index('--stage')+1];{'atlas':stage_atlas,'hcverify':stage_hcverify}[st]();return
    IC.lowprio(2);O=IC.O
    if not SMOKE:
        need=[IC.sha_file(ROOT/'atlas'/f) for f in IC.CODE_FILES]
        if not (CODE_REVIEW.exists() and all(h in CODE_REVIEW.read_text() for h in need)):
            raise SystemExit(f'REFUSE: pełny bieg I35 wymaga {CODE_REVIEW} z sha256 plików {IC.CODE_FILES}')
    if IC.PRED_F.exists():
        P=load(IC.PRED_F);s=P.pop('sha256');assert IC.sha_obj(P)==s,'prediction.json istnieje, ale sha się nie zgadza!'
        log('predykcja już zamrożona',s);return
    ev=IC.child_forward_evidence()
    if ev and (not SMOKE or SMALL):raise SystemExit(f'STOP S5: istnieje wynik/ślad forwardu 27B przed predykcją: {ev[:5]}')
    from atlas.todo_common import Ckpt
    ck=Ckpt(O/'predict_ckpt.json',meta=meta())
    # 0b. N-1: wymuszenie reguły pary (M-7)
    if not SMALL:
        ok,why=pair_rule_ok(IC.PAIR,load(IC.BASE/'I35'/'lineage_post.json'))
        if not ok:raise SystemExit(f'REFUSE M-7: PAIR=base niedozwolona: {why}')
    # 1. S0
    if not ck.done('map'):
        ms=IC.map_status()
        if ms['verdict']!='MAP_CONFIRMED':raise SystemExit(f"STOP S0: mapa niepotwierdzona dla pary {IC.PAIR}: {ms.get('verdict')} {ms.get('bad')}")
        ck.put('map',ms)
    # 2. S1
    if not ck.done('exposure'):
        rep=IC.exposure_report(strict=True);ck.put('exposure',rep);log('exposure ok',rep['n_files'],'plików; family_other',sorted(rep['family_other_hits']))
    # 3. wiersze
    sh=IC.tokenizer_shim(IC.PARENT);fit,test,info=IC.rows(sh);dig=IC.rows_digest(fit,test)
    if not ck.done('rows'):ck.put('rows',dict(digest=dig,split_info=info))
    assert ck.data['steps']['rows']['digest']==dig,'wiersze zmieniły się między biegami'
    # 4. atlas 9B (podproces)
    af=O/f'{IC.PARENT}{TAG}.json'
    s3=IC.require_s3(IC.PARENT)   # H-2
    if not ck.done('atlas9'):
        t0=time.time();IC.run_stage('atlas.heavy_I35_predict','atlas',RAM_ATLAS);ck=Ckpt(O/'predict_ckpt.json',meta=meta())
        a=load(af);assert a and a.get('battery_version')==3,'brak wyniku atlasu 9B'
        ck.put('atlas9',dict(file=os.path.relpath(af,ROOT),sha256=IC.sha_file(af),seconds_wall=time.time()-t0,atlas_seconds=a['seconds']))
    a=load(af);assert IC.sha_file(af)==ck.data['steps']['atlas9']['sha256'],'plik atlasu 9B zmieniony'
    assert all(a['split_info'][t]['shared_blocks']==[] for t in IC.HELDOUT if t in a['split_info']),'FIT/TEST współdzielą bloki'
    assert all(a['split_info'][t]==json.loads(json.dumps(info[t])) for t in IC.HELDOUT),'M-3: split_info atlasu != IC.rows (wiersze rozjechane)'
    # 5. reguła
    force=bool(SMOKE and os.environ.get('I35_SMOKE_FORCE','1' if SMALL else '0')=='1')
    conf,cands=parse_atlas(a,force=force);preds=make_predictions(conf,test);cs=cells_summary(preds)
    log('potwierdzone 9B',len(conf),'komórki',cs['n_cells'],'ocenialne',cs['n_eval_cells'],'zadania',cs['n_eval_tasks'])
    code={f:IC.sha_file(ROOT/'atlas'/f) for f in IC.CODE_FILES}
    base=dict(test='I35: dziedziczenie znaku efektu przy pogłębieniu Qwen3.5-9B -> Qwen3.5-27B',parent=IC.PARENT,child=IC.CHILD,pair=IC.PAIR,
              smoke=bool(SMOKE),small=SMALL,smoke_forced=force,map_spec=IC.MAP_SPEC,map=ck.data['steps']['map'],
              heldout=dict(far=IC.HELDOUT_FAR,near=IC.HELDOUT_NEAR,contrast=IC.HELD_CONTRAST,used_before=IC.USED_BEFORE,tasks_file_sha=IC.sha_file(IC.TASKS_F),exposure=ck.data['steps']['exposure']),
              rows=dict(per_task=IC.PER_TASK,battery=3,split_mode='hash',rng=11,digest=dig),atlas9=ck.data['steps']['atlas9'],
              criteria=CRITERIA,code=code,child_forwards=0,cells=cs,s3_parent=dict(file=f's3_{IC.PARENT}.json',sha256=IC.sha_file(O/f's3_{IC.PARENT}.json')))
    if (cs['n_eval_cells']<IC.MIN_CELLS or cs['n_eval_tasks']<IC.MIN_TASKS) and not SMOKE:   # S2 (L-1: także >=4 zadania)
        P=dict(base,predictions=preds,n_primary=len(preds),verdict='UNDERPOWERED_S2',frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'))
        s=IC.sha_obj(P);P['sha256']=s;save(IC.PRED_F,P);(O/'prediction.sha256').write_text(s+'\n');log('S2: UNDERPOWERED, zamrożone',s);return
    if not preds:raise SystemExit('brak predykcji (smoke bez kandydatów?)')
    # 6. wagi
    from atlas.stream_qwen35 import Weights
    if not ck.done('weights'):
        Wp=Weights(IC.model_dir(IC.PARENT));Wc=Weights(IC.model_dir(IC.CHILD));t0=time.time()
        byp={}
        for p in preds:byp.setdefault(p['pl'],[]).append(p)
        wres={};cosvecs={}
        for pl in sorted(byp):
            gp,up,dp=mlp_w(Wp,pl)
            for cl in IC.child_layers(pl):
                g,u,dc=mlp_w(Wc,cl);ffc=g.shape[0];rg=np.random.default_rng(3500+cl);null=rg.choice(ffc,min(200,ffc-1),replace=False)
                cv=colcos(dp,dc);cosvecs[(pl,cl)]=cv.numpy()
                for p in byp[pl]:
                    n=p['cn'];dd=min(gp.shape[1],g.shape[1]);r={}
                    for nm,a_,B in (('gate',gp[n,:dd],g[:,:dd]),('up',up[n,:dd],u[:,:dd]),('down',dp[:dd,n],dc[:dd].T)):
                        c=cosv(a_,B);x=float(c[n]);nl=c[null].numpy();r[nm]=dict(cos=x,z=float((x-nl.mean())/(nl.std()+1e-12)))
                    wres[f"{p['task']}|{p['parent']}|L{cl}"]=r
                del g,u,dc
            del gp,up,dp;log('wagi warstwa rodzica',pl,f'{time.time()-t0:.0f}s')
        for p in preds:
            for s_ in p['slots']:s_['weights']=wres[f"{p['task']}|{p['parent']}|L{s_['cl']}"]
            p['primary_cl']=IC.select_slot({s_['cl']:s_['weights']['down']['cos'] for s_ in p['slots']});p['child']=f"L{p['primary_cl']}N{p['cn']}"
        # kontrole
        NLc=IC.NL_CHILD;allidx={}
        for p in preds:
            for s_ in p['slots']:allidx.setdefault(s_['cl'],set()).add(p['cn'])
            tw=IC.twin(p['cn'])
            if tw is not None:allidx.setdefault(p['primary_cl'],set()).add(tw)
        ctrl={};cells={};pools={}
        byc={}
        for p in preds:byc.setdefault(p['primary_cl'],[]).append(p)
        for cl,ps in sorted(byc.items()):
            dc=mlp_w(Wc,cl)[2];wn=dc.norm(dim=0).numpy();ctrl.update(controls_for_layer(ps,cl,dc.shape[1],wn,allidx,NLc,None));del dc
        used=dict((k,set(v)) for k,v in allidx.items())
        for c in ctrl.values():
            for x in c['matched']+c['position']:l_,n_=NL(x);used.setdefault(l_,set()).add(n_)
        for p in preds:
            for s_ in p['slots']:
                key=f"{p['task']}|L{s_['cl']}"
                if key in cells:continue
                ffc=IC.FF_CHILD;rg2=np.random.default_rng(int(IC.sha_obj(['I35-rand',p['task'],s_['cl']])[:8],16))
                pool=np.setdiff1d(np.arange(IC.FF_PARENT),np.array(sorted(used.get(s_['cl'],set())),dtype=int))   # L-3: tylko n < ff rodzica
                cells[key]=[f"L{s_['cl']}N{int(j)}" for j in rg2.choice(pool,IC.N_RAND,replace=False)]
        cand_idx={}
        for c in cands+conf:cand_idx.setdefault((c['task'],c['l']),set()).add(c['n'])
        for p in preds:
            cpred=next(s_['weights']['down']['cos'] for s_ in p['slots'] if s_['cl']==p['primary_cl'])
            excl=cand_idx.get((p['task'],p['pl']),set())|{x for x in used.get(p['primary_cl'],set()) if x<IC.FF_PARENT}
            pools[f"{p['task']}|{p['child']}"]=dict(parent_layer=p['pl'],child_layer=p['primary_cl'],cos_pred=cpred,
                pool=hc_pool(cosvecs[(p['pl'],p['primary_cl'])],p,cpred,excl,['I35-hc',p['task'],p['parent'],p['primary_cl']]))
        ck.put('weights',dict(preds=preds,controls=ctrl,random_cells=cells,hc_pool=pools,seconds=time.time()-t0,
                              hc_pool_cos={k:{str(m):float(cosvecs[(v['parent_layer'],v['child_layer'])][m]) for m in v['pool']} for k,v in pools.items()}))
    W=ck.data['steps']['weights'];preds=W['preds']
    # 7. weryfikacja puli hc w 9B (podproces)
    if not ck.done('hcverify'):
        IC.run_stage('atlas.heavy_I35_predict','hcverify',RAM_HC);ck=Ckpt(O/'predict_ckpt.json',meta=meta())
    R=ck.data['steps']['hcverify']['margins'];R={tuple(k.split('||')):{int(i):v for i,v in d.items()} for k,d in R.items()}
    hc={};hc_log={}
    for p in preds:
        key=f"{p['task']}|{p['child']}";pl=W['hc_pool'][key];rows_=IC.cell_rows(test,p['task'],p['eval_cls']);b=R[(p['task'],'base')]
        acc=[];tried=[]
        for m in pl['pool']:
            e=[R[(p['task'],f"hc|L{p['pl']}N{m}")][i]-b[i] for i in rows_];ok=hc_accept(e,[test[i]['block'] for i in rows_])
            tried.append(dict(m=m,parent_eff=float(np.mean(e)),accepted=ok,cos=W['hc_pool_cos'][key][str(m)]))
            if ok and len(acc)<IC.N_HC:acc.append(f"L{p['primary_cl']}N{m}")
        hc[key]=acc;hc_log[key]=tried
    for c,v in W['controls'].items():v['highcos']=hc.get(c,[])
    short=[k for k,v in hc.items() if len(v)<IC.N_HC]
    # H3 łączna: losowe trójki z tych samych warstw
    joint={}
    for p in preds:
        if len(p['slots'])>1:
            rg=np.random.default_rng(int(IC.sha_obj(['I35-joint',p['task'],p['parent']])[:8],16))
            joint[f"{p['task']}|{p['parent']}"]=[f"L{s_['cl']}N{int(rg.integers(IC.FF_PARENT))}" for s_ in p['slots']]
    P=dict(base,n_primary=len(preds),predictions=preds,controls=W['controls'],random_cells=W['random_cells'],hc_verification=hc_log,hc_shortfall=short,
           joint_random=joint,rule=('neuron 9B potwierdzony regułą atlasu na zadaniu held-out -> ten sam indeks w każdej kopii z mapy '+IC.MAP_SPEC+
           '; H1 = kopia o max cos(down) (tylko wagi); znak = znak efektu 9B (eval_cls dla gałęzi per-klasa)'),
           frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'),verdict=f'frozen ({len(preds)} predykcji H1)')
    s=IC.sha_obj(P);P['sha256']=s;save(IC.PRED_F,P);(O/'prediction.sha256').write_text(s+'\n')
    log('PREDYKCJA ZAMROŻONA',s,'H1',len(preds),'komórki ocenialne',cs['n_eval_cells'],'braki hc',len(short))
    for p in preds:log(' ',p['task'],p['cell'],p['parent'],'->',p['child'],'znak',p['sign'],'cos down',{s_['offset']:round(s_['weights']['down']['cos'],3) for s_ in p['slots']})
# ------------------------------------------------------------------ selftest (bez modeli)
def selftest():
    IC.lowprio(1,idle=True)
    test=[dict(task='t',cls=c,block=f'b{i%6}') for i,c in enumerate(['x','y']*12)]+[dict(task='u',cls='x',block='q')]*4
    a={'results':{'t|L9N5|dla':dict(effect=0.6,ctrl_max=0.01,sign_agree=0.9,by_class={'x':0.7,'y':0.5},confirmed=True),
                  't|L3N7|con':dict(effect=0.1,ctrl_max=0.01,sign_agree=0.5,by_class={'x':-0.4,'y':0.2},confirmed=True),
                  't|L3N8|dla':dict(effect=0.05,ctrl_max=0.01,sign_agree=0.5,by_class={'x':0.0,'y':0.1},confirmed=False),
                  'u|L2N1|dla':dict(effect=0.2,ctrl_max=0.01,sign_agree=0.5,by_class={'x':0.2},confirmed=False)}}
    conf,cands=parse_atlas(a);assert len(conf)==2 and conf[1]['eval_cls']=='x' and conf[1]['effect']==-0.4 and conf[0]['eval_cls'] is None
    c2,_=parse_atlas(a,force=True);assert any(c['task']=='u' and c['smoke_forced'] for c in c2)
    old=IC.HELDOUT_NEAR;IC.HELDOUT_NEAR=['t']
    try:pr=make_predictions(conf,test)
    finally:IC.HELDOUT_NEAR=old
    assert pr[0]['near_far']=='near' and pr[1]['sign']==-1 and pr[1]['cell']=='t|x' and pr[0]['n_blocks']==6
    assert [s['cl'] for s in pr[0]['slots']]==IC.child_layers(9)
    cs=cells_summary(pr);assert cs['n_cells']==2
    wn=np.linspace(1,2,IC.FF_CHILD);p=dict(task='t',cn=10,pl=9)
    c=controls_for_layer([p],IC.child_layers(9)[0],IC.FF_CHILD,wn,{IC.child_layers(9)[0]:{10,11}},IC.NL_CHILD,None)
    k=list(c)[0];m=[NL(x)[1] for x in c[k]['matched']];assert 10 not in m and 11 not in m and len(m)==IC.N_MATCH
    assert len(c[k]['position'])==(3 if len(IC.child_layers(9))>1 else 2),c[k]
    cv=np.zeros(IC.FF_PARENT);cv[:50]=0.6;cv[50:100]=0.62;cv[100:]=0.1
    pool=hc_pool(cv,dict(cn=3),0.6,{4,5},['s']);assert len(pool)==IC.HC_POOL and 3 not in pool and 4 not in pool and all(cv[m]>=0.55 for m in pool)
    assert pool==hc_pool(cv,dict(cn=3),0.6,{4,5},['s'])
    assert hc_accept([0.01,-0.02,0.03,0.0],['a','a','b','b']) and not hc_accept([0.01,0.2,0.0,0.0],['a','a','b','b'])
    assert pair_rule_ok('post',None)[0] and not pair_rule_ok('base',None)[0]
    assert not pair_rule_ok('base',dict(verdict='MAP_CONFIRMED'))[0] and pair_rule_ok('base',dict(verdict='MAP_NOT_CONFIRMED'))[0]
    print('SELFTEST heavy_I35_predict OK');return True
if __name__=='__main__':
    if '--selftest' in sys.argv:sys.exit(0 if selftest() else 1)
    main()

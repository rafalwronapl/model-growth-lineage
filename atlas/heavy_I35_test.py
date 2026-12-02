"""TEST I35, etap TEST (SZKIC 2026-11-16): ablacja ZAMROŻONYCH predykcji i kontroli w Qwen3.5-27B.

Odmowa startu gdy: brak prediction.json / sha kanoniczne (bez pola sha256) różne od pola lub prediction.sha256; flagi smoke/small
różne; heavy_I35_common / heavy_I35_test / stream_qwen35 / stream_atlas / tasks / stream_redundancy zmienione od zamrożenia;
odbudowany digest wierszy (tokenizer 27B) inny; bieg PEŁNY bez analysis/audyt_20261116_claude/I35_REVIEW_RESOLVED zawierającego
sha predykcji; smoke na PRAWDZIWYM 27B, zanim zamrożono pełną predykcję I35/prediction.json (S5). verdict UNDERPOWERED_S2 -> wynik
bez forwardu 27B.
Etap ablate (PODPROCES; przed startem wait_ram(I35_RAM_TEST=11 GB) i przyrost swapu <= 2 GB w orkiestratorze bez modelu, S4):
 jeden strumieniowy przebieg 27B (stream_qwen35.run_variants: wszystkie warianty na jednej załadowanej warstwie, checkpoint po
 warstwie, wznawianie; limit stanu I35_MAX_H_GB=3 -> kilka przebiegów; guard RAM -> checkpoint + kod 75 -> orkiestrator czeka i
 wznawia: pauza, nie kill). Warianty: kopie 'cp|' (wszystkie sloty: H1 + H2), 'rand|', 'pos|', 'match|', 'hc|', bliźniaki 'tw|',
 ablacje łączne 'joint|' / 'jointrand|' (H3). Marginesy per wiersz -> test_ckpt.json.
Opcjonalnie (I35_ATLAS27=1): niezależny atlas 27B (stream_atlas.main, te same wiersze) -> recall i baseline DLA (≈10-14 h).
Ocena: evaluate() wg prediction['criteria'] (zamrożone). Wynik: I35/result.json + RESULT.md.
Selftest bez modeli: --selftest (syntetyczne marginesy: scenariusze SUPPORTED / COPY_NOT_FUNCTION / NOT_SUPPORTED / UNDERPOWERED, H2).
"""
import sys,os,re,json,time
from pathlib import Path
import numpy as np
from atlas import heavy_I35_common as IC
from atlas.heavy_I35_common import ROOT,SMOKE,SMALL,log,load,save,holm,boot_p,fisher_greater,cochran_armitage,weaker
REVIEW=ROOT/'analysis'/'audyt_20261116_claude'/'I35_REVIEW_RESOLVED'
RAM_TEST=float(os.environ.get('I35_RAM_TEST','1' if SMALL else '11'))
MAX_H_GB=float(os.environ.get('I35_MAX_H_GB','0.2' if SMALL else '3'))
GUARD_MIN_FREE=float(os.environ.get('I35_GUARD_MIN_FREE','0.3' if SMALL else '2.0'))   # M-2
CHECKED=('heavy_I35_common.py','heavy_I35_test.py','stream_qwen35.py','stream_atlas.py','tasks.py','stream_redundancy.py','todo_common.py')
def NL(nm):l,n=map(int,re.match(r'L(\d+)N(\d+)$',nm).groups());return l,n
def load_prediction():
    if not IC.PRED_F.exists():raise SystemExit(f'REFUSE: brak {IC.PRED_F} (najpierw atlas.heavy_I35_predict)')
    P=load(IC.PRED_F);s=P.pop('sha256',None)
    if s is None or IC.sha_obj(P)!=s:raise SystemExit('REFUSE: sha256 prediction.json niezgodne (zmiana po zamrożeniu)')
    sf=IC.O/'prediction.sha256'
    if not sf.exists() or sf.read_text().strip()!=s:raise SystemExit('REFUSE: brak lub inny prediction.sha256')
    if bool(P['smoke'])!=bool(SMOKE) or bool(P['small'])!=SMALL or P['pair']!=IC.PAIR:raise SystemExit('REFUSE: flagi smoke/small/pair inne niż w predykcji')
    for f in CHECKED:
        if IC.sha_file(ROOT/'atlas'/f)!=P['code'][f]:raise SystemExit(f'REFUSE: atlas/{f} zmieniony od zamrożenia predykcji')
    return P,s
def build_variants(P):
    V=[]
    for p in P['predictions']:
        t=p['task']
        for s_ in p['slots']:V.append((t,f"cp|L{s_['cl']}N{p['cn']}",{s_['cl']:[p['cn']]}))
        c=P['controls'][f"{t}|{p['child']}"]
        for kind in ('matched','position','highcos'):
            for x in c.get(kind,[]):V.append((t,{'matched':'match|','position':'pos|','highcos':'hc|'}[kind]+x,{NL(x)[0]:[NL(x)[1]]}))
        tw=IC.twin(p['cn'])
        if tw is not None:V.append((t,f"tw|L{p['primary_cl']}N{tw}",{p['primary_cl']:[tw]}))
        if len(p['slots'])>1:
            V.append((t,f"joint|{p['parent']}",{s_['cl']:[p['cn']] for s_ in p['slots']}))
            jr={}
            for x in P['joint_random'][f"{t}|{p['parent']}"]:l_,n_=NL(x);jr.setdefault(l_,[]).append(n_)
            V.append((t,f"jointrand|{p['parent']}",jr))
    for k,cs in P['random_cells'].items():
        t=k.split('|')[0]
        for x in cs:V.append((t,'rand|'+x,{NL(x)[0]:[NL(x)[1]]}))
    seen=set();return [v for v in V if not ((v[0],v[1]) in seen or seen.add((v[0],v[1])))]
def perm_cells_p(obs,probs):
    """H-1: dokładny test permutacyjny po komórkach. W komórce c etykieta 'predykcja' jest wymienialna z każdą repliką kontroli,
    więc pod H0 wartość przypisana predykcji to losowy element {predykcja, repliki}: Bernoulli(k_c/(R_c+1)); p = P(suma >= obs)."""
    dist=np.array([1.0])
    for q in probs:dist=np.convolve(dist,[1-q,q])
    return float(min(1.0,dist[int(obs):].sum()))
# ------------------------------------------------------------------ ocena (czysta funkcja na marginesach)
def evaluate(P,R,test,A27=None,cfg=None):
    rows_t={}
    for i,r in enumerate(test):rows_t.setdefault(r['task'],[]).append(i)
    def d(t,lab,cls=None):
        b=R[(t,'base')];v=R[(t,lab)];return np.array([v[i]-b[i] for i in rows_t[t] if cls is None or test[i]['cls']==cls])
    def bl(t,cls=None):return [test[i]['block'] for i in rows_t[t] if cls is None or test[i]['cls']==cls]
    cells=P['random_cells']
    def rmat(t,cl,excl=None,cls=None):return np.stack([d(t,'rand|'+c,cls) for c in cells[f'{t}|L{cl}'] if c!=excl])
    def one(t,lab,cl,sign,cls=None,excl=None):
        # L-5 (recenzja): każdy test porównywany z pulą 9 kontroli losowych: kontrola r -> pozostałe 9 (leave-one-out),
        # predykcja i pozostałe rodziny -> pula bez ostatniej (10.) kontroli losowej komórki.
        if excl is None:excl=cells[f'{t}|L{cl}'][-1]
        e=d(t,lab,cls);C=rmat(t,cl,excl,cls);eff=float(e.mean());cm=float(np.abs(C.mean(1)).max())
        return dict(eff=eff,ctrl_max=cm,p=boot_p(e,C,bl(t,cls),sign,B=IC.BOOT_B),sign_ok=bool(np.sign(eff)==sign),size_ok=bool(abs(eff)>cm),abs_ok=bool(abs(eff)>=IC.ABS_THR))
    def judge(fam):
        hh=holm([x['p'] for x in fam]) if fam else []
        for x,h in zip(fam,hh):x['holm']=bool(h);x['hit']=bool(h and x['sign_ok'] and x['size_ok'] and x['abs_ok'])
        return fam
    def cellhits(items):
        ce={}
        for c,h in items:ce.setdefault(c,[]).append(h)
        return {k:bool(np.mean(v)>=0.5) for k,v in ce.items()}
    def gate(sub):
        pr=judge([dict(p,**one(p['task'],f"cp|{p['child']}",p['primary_cl'],p['sign'],p.get('eval_cls'))) for p in sub]);n=len(pr);hits=sum(x['hit'] for x in pr)
        cell_hits=cellhits([(x['cell'],x['hit']) for x in pr]);n_tasks=len({k.split('|')[0] for k in cell_hits})
        fams={}   # rodzina -> repliki; replika = [(komórka, trafienie)]
        for r in range(IC.N_RAND):
            fam=judge([one(p['task'],'rand|'+cells[f"{p['task']}|L{p['primary_cl']}"][r],p['primary_cl'],p['sign'],p.get('eval_cls'),
                           excl=cells[f"{p['task']}|L{p['primary_cl']}"][r]) for p in sub])
            if fam:fams.setdefault('random',[]).append([(p['cell'],x['hit']) for p,x in zip(sub,fam)])
        for kind,lab,J in (('position','pos|',3),('matched','match|',IC.N_MATCH),('highcos','hc|',IC.N_HC)):
            for j in range(J):
                ps=[p for p in sub if j<len(P['controls'][f"{p['task']}|{p['child']}"].get(kind,[]))]
                fam=judge([one(p['task'],lab+P['controls'][f"{p['task']}|{p['child']}"][kind][j],p['primary_cl'],p['sign'],p.get('eval_cls')) for p in ps])
                if fam:fams.setdefault(kind,[]).append([(p['cell'],x['hit']) for p,x in zip(ps,fam)])
        nhc_short=sum(len(P['controls'][f"{p['task']}|{p['child']}"].get('highcos',[]))<IC.N_HC for p in sub)
        rates={}
        for k in ('random','position','matched','highcos'):
            reps=fams.get(k,[]);ch=[cellhits(rp) for rp in reps]
            per_cell={c:[h[c] for h in ch if c in h] for c in cell_hits};pc=[c for c in cell_hits if per_cell[c]]
            obs=sum(cell_hits[c] for c in pc);probs=[(cell_hits[c]+sum(per_cell[c]))/(1+len(per_cell[c])) for c in pc]
            th=sum(x for rp in reps for _,x in rp);tn=sum(len(rp) for rp in reps)
            rates[k]=dict(cell_rate=float(np.mean([np.mean(per_cell[c]) for c in pc])) if pc else None,n_cells=len(pc),n_reps=len(reps),
                          pred_cell_rate_same_cells=float(np.mean([cell_hits[c] for c in pc])) if pc else None,
                          perm_p=perm_cells_p(obs,probs) if pc else 1.0,hits=th,n=tn,rate=th/tn if tn else None,
                          fisher_predictions_descriptive=fisher_greater(hits,n,th,tn))
        crate=float(np.mean(list(cell_hits.values()))) if cell_hits else 0.0
        gt=lambda k:rates[k]['n_cells']>0 and rates[k]['pred_cell_rate_same_cells']>rates[k]['cell_rate']
        base_ok=bool(crate>=0.5 and gt('random') and gt('position') and gt('matched') and rates['random']['perm_p']<0.05)
        hc_power=bool(rates['highcos']['n']>=2*n and nhc_short<=0.25*n and rates['highcos']['n_cells']==len(cell_hits))   # H-3
        hc_ok=bool(gt('highcos') and rates['highcos']['perm_p']<0.05)
        if len(cell_hits)<IC.MIN_CELLS or n_tasks<IC.MIN_TASKS:v='UNDERPOWERED'
        elif base_ok and hc_ok:v='I35_SUPPORTED'
        elif base_ok and not hc_power:v='HC_UNDERPOWERED'
        elif base_ok:v='COPY_NOT_FUNCTION'
        else:v='I35_NOT_SUPPORTED'
        atl=sum(bool(x['sign_ok'] and abs(x['eff'])>=IC.ATLAS_ABS and abs(x['eff'])>=IC.ATLAS_X*x['ctrl_max']) for x in pr)
        return dict(verdict=v,n_pred=n,hits=hits,precision=hits/n if n else 0.0,n_cells=len(cell_hits),n_tasks=n_tasks,cell_hits=cell_hits,
                    cell_hit_rate=crate if cell_hits else None,controls=rates,base_ok=base_ok,highcos_ok=hc_ok,highcos_power=hc_power,
                    hc_shortfall_preds=nhc_short,atlas_rule=dict(hits=atl,rate=atl/n if n else None),
                    tasks_with_hit=sorted({x['task'] for x in pr if x['hit']}),primary=pr)
    preds=P['predictions'];ev=[p for p in preds if p['evaluable']]
    G=dict(all=gate(preds),robust=gate(ev));Gf=dict(all=gate([p for p in preds if p['near_far']=='far']),robust=gate([p for p in ev if p['near_far']=='far']))
    verdict=weaker(G['all']['verdict'],G['robust']['verdict']);vfar=weaker(Gf['all']['verdict'],Gf['robust']['verdict'])
    # M-1: wrażliwość bez zadań, których wybór mógł być pod wpływem copy_roles_q35 (logit lens wag 27B)
    SENS=('pronoun_his','truefalse');Gs=dict(all=gate([p for p in preds if p['task'] not in SENS]),robust=gate([p for p in ev if p['task'] not in SENS]))
    vsens=weaker(Gs['all']['verdict'],Gs['robust']['verdict'])
    # H2 (M-4): pierwszorzędnie w obrębie neuronu: licznik tau Kendalla cos(down) vs s*(eff - średnia kontroli losowych warstwy)
    # po kopiach, jednostronny test znaków po neuronach. CA po tercylach cos i porządek offsetów -- opisowo.
    h2=[];within=[]
    for p in preds:
        if len(p['slots'])<2:continue
        vals=[]
        for s_ in p['slots']:
            x=one(p['task'],f"cp|L{s_['cl']}N{p['cn']}",s_['cl'],p['sign'],p.get('eval_cls'))
            rc=float(rmat(p['task'],s_['cl'],cells[f"{p['task']}|L{s_['cl']}"][-1],p.get('eval_cls')).mean())
            h2.append(dict(task=p['task'],parent=p['parent'],cl=s_['cl'],offset=s_['offset'],cos_down=s_['weights']['down']['cos'],primary=s_['cl']==p['primary_cl'],**x))
            vals.append((s_['weights']['down']['cos'],p['sign']*(x['eff']-rc)))
        tau=sum(np.sign(a[0]-b[0])*np.sign(a[1]-b[1]) for i,a in enumerate(vals) for b in vals[i+1:])
        within.append(dict(task=p['task'],parent=p['parent'],tau_num=float(tau)))
    judge(h2)
    from math import comb
    nz=[w for w in within if w['tau_num']!=0];kpos=sum(w['tau_num']>0 for w in nz)
    psign=float(sum(comb(len(nz),k) for k in range(kpos,len(nz)+1))/2**len(nz)) if nz else 1.0
    h2v='UNDERPOWERED' if len(within)<6 else ('GRADIENT_COS' if psign<0.05 else 'NO_GRADIENT')
    by_off={}
    for x in h2:by_off.setdefault(x['offset'],[]).append(x['hit'])
    if len(h2)>=6:
        q=np.quantile([x['cos_down'] for x in h2],[1/3,2/3]);ter=[int(np.searchsorted(q,x['cos_down'],side='right')) for x in h2]
        hh=[sum(x['hit'] for x,t in zip(h2,ter) if t==k) for k in range(3)];nn=[sum(1 for t in ter if t==k) for k in range(3)]
        z,pz=cochran_armitage(hh,nn)
    else:hh=nn=None;z=pz=None
    H2=dict(verdict=h2v,n_neurons=len(within),sign_test=dict(n_nonzero=len(nz),positive=kpos,p=psign),within=within,n=len(h2),
            by_offset={str(k):dict(n=len(v),hits=int(sum(v)),rate=float(np.mean(v))) for k,v in sorted(by_off.items())},
            tercile_hits=hh,tercile_n=nn,ca_z_descriptive=z,ca_p_descriptive=pz,
            forecast_order_holds_descriptive=(lambda r:None if len(r)<3 else bool(r[2]>r[1]>r[0]))([np.mean(by_off[k]) for k in sorted(by_off)]) if by_off else None,units=h2)
    # H3
    h3=[]
    for p in preds:
        if len(p['slots'])<2:continue
        t=p['task'];c=p.get('eval_cls');j=d(t,f"joint|{p['parent']}",c);jr=d(t,f"jointrand|{p['parent']}",c)
        sm=sum(float(d(t,f"cp|L{s_['cl']}N{p['cn']}",c).mean()) for s_ in p['slots'])
        h3.append(dict(task=t,parent=p['parent'],joint=float(j.mean()),sum_single=sm,joint_random=float(jr.mean()),sign=p['sign']))
    # H4
    h4=[]
    for p in preds:
        tw=IC.twin(p['cn'])
        if tw is None:continue
        x=one(p['task'],f"tw|L{p['primary_cl']}N{tw}",p['primary_cl'],p['sign'],p.get('eval_cls'))
        h4.append(dict(task=p['task'],parent=p['parent'],twin=f"L{p['primary_cl']}N{tw}",**x,hit_noholm=bool(x['p']<0.05 and x['sign_ok'] and x['size_ok'] and x['abs_ok'])))
    rec=None
    if A27:
        conf=[k for k,v in A27['results'].items() if v['confirmed']];key=lambda k:(k.split('|')[0],k.split('|')[1])
        ps={(p['task'],p['child']) for p in preds};anyc={(p['task'],f"L{s_['cl']}N{p['cn']}") for p in preds for s_ in p['slots']}
        cand=sum(len(v) for v in A27['candidates'].values())
        rec=dict(confirmed_27B=len(conf),in_primary=sum(key(k) in ps for k in conf),in_any_copy=sum(key(k) in anyc for k in conf),
                 dla_rate=len(conf)/max(1,cand),candidates=cand)
    return dict(verdict=verdict,verdict_far=vfar,verdict_sens_no_copyroles=vsens,gate=G,gate_far=Gf,gate_sens=Gs,H2=H2,H3=h3,H4=h4,recall=rec,cost=cfg or {},
                sign_accuracy=float(np.mean([x['sign_ok'] for x in G['all']['primary']])) if preds else None)
# ------------------------------------------------------------------ etapy
def plan_report(P,test,sec_per_layer=None):
    """M-6: liczba wariantów, przebiegów (limit stanu MAX_H_GB) i ETA bez forwardów -> O/plan_report.json."""
    from atlas.stream_qwen35 import _plan_passes
    V=build_variants(P);tg={}
    for i,r in enumerate(test):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    d=5120 if not SMALL else 64;ps=_plan_passes(V,tg,d,MAX_H_GB);spl=sec_per_layer or float(os.environ.get('I35_SEC_PER_LAYER','90'))
    rows_per_var=len(test);eta=len(ps)*IC.NL_CHILD*spl*(1+len(V)/max(1,len(ps))/20)
    r=dict(n_variants=len(V),n_passes=len(ps),max_h_gb=MAX_H_GB,n_test_rows=rows_per_var,sec_per_layer_assumed=spl,
           eta_hours_rough=eta/3600,note='ETA zgrubna: przebiegi x warstwy x s/warstwę (odczyt) x narzut batcha; zmierzyć na smoke 9B/27B',
           by_kind={k:sum(1 for _,l,_ in V if l.startswith(k)) for k in ('cp|','rand|','pos|','match|','hc|','tw|','joint|','jointrand|')})
    save(IC.O/'plan_report.json',r);log('PLAN',r);return r
def stage_ablate():
    IC.lowprio(2);from atlas.todo_common import Ckpt
    from atlas.stream_qwen35 import Stream35,run_variants,Pause
    P,psha=load_prediction();ck=Ckpt(IC.O/'test_ckpt.json',meta=dict(prediction_sha=psha,child=IC.CHILD,smoke=SMOKE,small=SMALL))
    sh=IC.tokenizer_shim(IC.CHILD);fit,test,_=IC.rows(sh)
    if IC.rows_digest(fit,test)!=P['rows']['digest']:raise SystemExit('REFUSE: wiersze (tokenizer 27B) inne niż zamrożone')
    V=build_variants(P);sig=dict(psha=psha,n=len(V),labels=IC.sha_obj([(a,b) for a,b,_ in V]))
    IC.log_child_forward(f'ablate {len(V)} variants')
    S=Stream35(IC.model_dir(IC.CHILD));t0=time.time()
    try:R=run_variants(S,test,V,ck=IC.O/'test_ablation.partial.pt',sig=sig,max_h_gb=MAX_H_GB,ck_every=4,guard=IC.ram_guard(GUARD_MIN_FREE,IC.stage_swap_base()),log=log)
    except Pause as e:log('PAUSE',e);sys.exit(IC.EX_PAUSE)
    prev=ck.data['steps'].get('ablation_partial_seconds',0)
    ck.put('ablation',dict(seconds_last_segment=time.time()-t0,n_variants=len(V),margins={f'{t}||{lab}':{str(i):v for i,v in d.items()} for (t,lab),d in R.items()}))
def stage_atlas27():
    IC.lowprio(2);from atlas.stream_qwen35 import install
    IC.log_child_forward('atlas27');SA=install();SA.CONTRAST=dict(IC.HELD_CONTRAST);SA.OUT=IC.O;IC.require_models_link(IC.CHILD)
    SA.main(IC.CHILD,str(IC.K),str(IC.N_CTRL_ATLAS),str(IC.PER_TASK),'_atlasI35','hash','3')
def main():
    if '--stage' in sys.argv:
        st=sys.argv[sys.argv.index('--stage')+1];{'ablate':stage_ablate,'atlas27':stage_atlas27}[st]();return
    IC.lowprio(2);P,psha=load_prediction();O=IC.O
    if '--plan' in sys.argv:   # M-6: bez forwardów
        plan_report(P,IC.rows(IC.tokenizer_shim(IC.CHILD))[1]);return
    if not SMOKE and not (REVIEW.exists() and psha in REVIEW.read_text()):raise SystemExit(f'REFUSE: pełny bieg wymaga {REVIEW} z sha predykcji')
    if SMOKE and not SMALL and not IC.FULL_PRED_F.exists():raise SystemExit('REFUSE S5: smoke na prawdziwym 27B dopiero po zamrożeniu pełnej I35/prediction.json')
    if P['verdict']=='UNDERPOWERED_S2':
        save(O/'result.json',dict(test=P['test'],prediction_sha256=psha,verdict='UNDERPOWERED',reason='S2: < 6 ocenialnych komórek w atlasie 9B; 0 forwardów 27B'));log('UNDERPOWERED (S2)');return
    from atlas.todo_common import Ckpt
    ck=Ckpt(O/'test_ckpt.json',meta=dict(prediction_sha=psha,child=IC.CHILD,smoke=SMOKE,small=SMALL))
    sh=IC.tokenizer_shim(IC.CHILD);fit,test,_=IC.rows(sh)
    if IC.rows_digest(fit,test)!=P['rows']['digest']:raise SystemExit('REFUSE: wiersze (tokenizer 27B) inne niż zamrożone')
    A27=None
    if os.environ.get('I35_ATLAS27')=='1':
        af=O/f'{IC.CHILD}_atlasI35.json'
        if not ck.done('atlas27'):
            IC.run_stage('atlas.heavy_I35_test','atlas27',RAM_TEST);ck=Ckpt(O/'test_ckpt.json',meta=dict(prediction_sha=psha,child=IC.CHILD,smoke=SMOKE,small=SMALL))
            ck.put('atlas27',dict(file=os.path.relpath(af,ROOT),sha256=IC.sha_file(af)))
        A27=load(af)
    if not ck.done('ablation'):
        IC.require_s3(IC.CHILD);plan_report(P,test)   # H-2, M-6
        t0=time.time();IC.run_stage('atlas.heavy_I35_test','ablate',RAM_TEST);ck=Ckpt(O/'test_ckpt.json',meta=dict(prediction_sha=psha,child=IC.CHILD,smoke=SMOKE,small=SMALL))
        ck.data['steps']['ablation']['seconds_wall_incl_pauses']=time.time()-t0;ck.save()
    M=ck.data['steps']['ablation'];R={tuple(k.split('||')):{int(i):v for i,v in d.items()} for k,d in M['margins'].items()}
    res=evaluate(P,R,test,A27,dict(ablation_seconds_last_segment=M.get('seconds_last_segment'),wall_incl_pauses=M.get('seconds_wall_incl_pauses'),
                                    n_variants=M['n_variants'],atlas9_seconds=P['atlas9'].get('atlas_seconds'),child_forwards_for_selection=0))
    out=dict(test=P['test'],prediction_sha256=psha,parent=P['parent'],child=P['child'],pair=P['pair'],smoke=bool(SMOKE),small=SMALL,criteria=P['criteria'],
             **res,verdict_text=res['verdict']+(' (SMOKE: tylko ścieżka kodu)' if SMOKE else ''),finished=time.strftime('%Y-%m-%d %H:%M:%S'),code_sha=IC.sha_file(Path(__file__)))
    save(O/'result.json',out);G=res['gate']
    md=[f"# Test I35 ({P['parent']} -> {P['child']}) — {out['verdict_text']}",f"prediction sha256 `{psha}`",'',
        f"werdykt (słabszy z pełnej i odpornej): **{res['verdict']}**; far: **{res['verdict_far']}**; H2: **{res['H2']['verdict']}**",'',
        '| bramka | werdykt | predykcje | trafienia | precyzja | komórki | zadania | trafione komórki | losowe: komórki (perm p) | pozycyjne | dopasowane | hc | Fisher los. (opis.) | Fisher hc (opis.) | reguła atlasu |',
        '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for nm,g in (('pełna',G['all']),('odporna >=5 bloków',G['robust']),('far pełna',res['gate_far']['all']),('far odporna',res['gate_far']['robust']),('bez pronoun_his/truefalse (M-1)',res['gate_sens']['robust'])):
        c=g['controls'];f=lambda k:f"{c[k]['cell_rate']} (p={c[k]['perm_p']:.3g}; pred {c[k]['hits']}/{c[k]['n']})"
        md.append(f"| {nm} | {g['verdict']} | {g['n_pred']} | {g['hits']} | {g['precision']:.2f} | {g['n_cells']} | {g['n_tasks']} | {g['cell_hit_rate']} | {f('random')} | {f('position')} | {f('matched')} | {f('highcos')} | {c['random']['fisher_predictions_descriptive']:.3g} | {c['highcos']['fisher_predictions_descriptive']:.3g} | {g['atlas_rule']['hits']}/{g['n_pred']} |")
    md+=['','Uwaga (N-2): jeśli choć jedna komórka nie ma kontroli hc (pula wysoki-cos pusta), bramka z pozytywnym wynikiem bazowym daje HC_UNDERPOWERED, a nie SUPPORTED/COPY_NOT_FUNCTION '
         f"(wymóg: kontrola hc w każdej komórce, testów hc >= 2*n_pred, braki <= 25%); pełna bramka: braki hc {G['all']['hc_shortfall_preds']}, moc hc {G['all']['highcos_power']}."]
    md+=['',f"H2 (w obrębie neuronu, test znaków): {res['H2']['sign_test']}; opisowo: offsety {res['H2']['by_offset']}, tercyle {res['H2']['tercile_hits']}/{res['H2']['tercile_n']}, CA p={res['H2']['ca_p_descriptive']}",'',
         '| zadanie | komórka | rodzic | kopia H1 | znak | eff | ctrl_max | p | Holm | trafienie |','|---|---|---|---|---|---|---|---|---|---|']
    md+=[f"| {x['task']} | {x['cell']} | {x['parent']} | {x['child']} | {x['sign']} | {x['eff']:.3f} | {x['ctrl_max']:.3f} | {x['p']:.4f} | {x['holm']} | {x['hit']} |" for x in G['all']['primary']]
    (O/'RESULT.md').write_text('\n'.join(md)+'\n',encoding='utf-8');log('WERDYKT',res['verdict'],'far',res['verdict_far'],'H2',res['H2']['verdict'])
# ------------------------------------------------------------------ selftest (bez modeli)
def _synthetic(scn,rng):
    """syntetyczna predykcja + marginesy. scn: 'supported' / 'copy' (hc też działa) / 'null' / 'few' (2 zadania)."""
    tasks=['t1','t2','t3','t4'] if scn!='few' else ['t1','t2'];test=[];R={}
    for t in tasks:
        for b in range(6):
            for k in range(4):test.append(dict(task=t,cls='a' if k%2 else 'b',block=f'{t}b{b}'))
    preds=[];cells={};ctrl={}
    for ti,t in enumerate(tasks):
        for j,cls in enumerate(('a','b')):
            pl=10+j;cn=100+ti*10+j;sl=[dict(cl=pl+o,offset=o,weights=dict(down=dict(cos=0.1+0.2*k))) for k,o in enumerate((0,16,32))]
            p=dict(task=t,near_far='far' if ti%2 else 'near',parent=f'L{pl}N{cn}',pl=pl,cn=cn,eval_cls=cls,cell=f'{t}|{cls}',n_blocks=6,evaluable=True,
                   sign=1 if j==0 else -1,slots=sl,primary_cl=pl+32,child=f'L{pl+32}N{cn}')
            preds.append(p)
            for s_ in sl:cells.setdefault(f"{t}|L{s_['cl']}",[f"L{s_['cl']}N{5000+q}" for q in range(10)])
            ctrl[f"{t}|{p['child']}"]=dict(matched=[f"L{pl+32}N{6000+q+cn}" for q in range(4)],position=[f"L{pl+31}N{cn}",f"L{pl+33}N{cn}"],highcos=[] if scn=='nohc' else [f"L{pl+32}N{7000+q+cn}" for q in range(2)])
    P=dict(predictions=preds,random_cells=cells,controls=ctrl,joint_random={f"{p['task']}|{p['parent']}":[f"L{s_['cl']}N1" for s_ in p['slots']] for p in preds})
    labs=[l for _,l,_ in build_variants(P)]
    idx={t:[i for i,r in enumerate(test) if r['task']==t] for t in tasks}
    for t in tasks:
        R[(t,'base')]={i:0.0 for i in idx[t]}
        for lab in labs:R[(t,lab)]={i:float(rng.normal(0,0.01)) for i in idx[t]}
    for p in preds:
        t=p['task']
        for k,s_ in enumerate(p['slots']):
            mag=0.0 if scn=='null' else (0.5*k if k else 0.0)   # kopia +32 najsilniejsza -> gradient H2
            for i in idx[t]:R[(t,f"cp|L{s_['cl']}N{p['cn']}")][i]+=p['sign']*mag
        if scn=='copy':
            for x in ctrl[f"{t}|{p['child']}"]['highcos']:
                for i in idx[t]:R[(t,'hc|'+x)][i]+=p['sign']*1.0
    return P,R,test
def selftest():
    IC.lowprio(1,idle=True);rng=np.random.default_rng(0);out={};IC.BOOT_B=1000   # tylko selftest: krótszy bootstrap (min p 1e-3 < Holm 0.05/24)
    for scn,want in (('supported','I35_SUPPORTED'),('copy','COPY_NOT_FUNCTION'),('null','I35_NOT_SUPPORTED'),('few','UNDERPOWERED'),('nohc','HC_UNDERPOWERED')):
        P,R,test=_synthetic(scn,rng);r=evaluate(P,R,test);out[scn]=r['verdict']
        assert r['verdict']==want,(scn,r['verdict'],r['gate']['all']['controls'],r['gate']['all']['fisher_highcos'])
        if scn=='supported':
            assert r['H2']['verdict']=='GRADIENT_COS' and r['H2']['by_offset']['32']['rate']>r['H2']['by_offset']['0']['rate'],r['H2']['by_offset']
            assert len(r['H3'])==len(P['predictions']) and all(x['joint']==x['joint'] for x in r['H3'])
    # próg absolutny: efekt 0.05 (istotny, > kontroli) nie jest trafieniem
    P,R,test=_synthetic('supported',rng)
    for p in P['predictions']:
        for i in R[(p['task'],f"cp|{p['child']}")]:R[(p['task'],f"cp|{p['child']}")][i]=p['sign']*0.05+float(rng.normal(0,0.001))
    r=evaluate(P,R,test);assert r['gate']['all']['hits']==0,'próg absolutny nie działa'
    # bramka odporna: komórki z < 5 blokami -> robust UNDERPOWERED -> słabszy werdykt
    P,R,test=_synthetic('supported',rng)
    for p in P['predictions'][:5]:p['evaluable']=False
    r=evaluate(P,R,test);assert r['gate']['all']['verdict']=='I35_SUPPORTED' and r['verdict']=='UNDERPOWERED',(r['gate']['robust']['verdict'])
    print('SELFTEST heavy_I35_test OK',out);return True
if __name__=='__main__':
    if '--selftest' in sys.argv:sys.exit(0 if selftest() else 1)
    main()

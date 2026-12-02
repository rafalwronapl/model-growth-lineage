"""FAMILIES Q1 — znak i kompensacja kopii głębokości (miara A3 na zadaniach Testu I; NIE replikacja A3 na zadaniach A3) + kontrola
„neuron spoza rodowodu o tym samym kierunku zapisu” wg Rundy 2 (analysis/lineage_control_writedir_20261118/PREREG.md §Runda 2).
Wg recenzji Fable RODZINY_PREREG (B1, H2, H3, H4, L3). 0 forwardów przy pisaniu; selftest: python -m atlas.heavy_F_selftest.

Użycie (kolejno; każdy etap z checkpointem, atomowy zapis, BelowNormal, strażnik RAM):
  python -m atlas.heavy_F_comp <para> q1atlas          przesiew Q1 rodzica: stream_atlas.main K=14 (FROZEN1 wymagany), tag _atlasF_Q1
  python -m atlas.heavy_F_comp <para> select           komórki-kandydaci + kontrole kierunku z WAG (0 forwardów) -> comp_design.json
  python -m atlas.heavy_F_comp <para> run --model parent   pomiar rodzica (wiersze Q1)
  python -m atlas.heavy_F_comp <para> run --model child    pomiar kopii + kontroli (wymaga FROZEN2_<para>.json z sha comp_design)
  python -m atlas.heavy_F_comp <para> analyze          werdykty -> result_comp.json

KOMÓRKA (B1): (neuron rodzica, zadanie, klasa). Neurony: wpisy przesiewu Q1 (K=14, ta sama FC.confirmed()) + komórki potwierdzone
  w przesiewie środkowym (screen_parent.json), z wyłączeniem warstwy ostatniej rodzica/kopii (FC.comp_eligible); warstwa
  przedostatnia flagowana (wyniki z i bez, L3). Klasa wchodzi, gdy: >= FR.Q1_MIN_ROWS wierszy Q1 tej klasy, |a_rodzic| >= 0,3,
  zadanie przechodzi bramkę jakości bazowej (margines > 0 w >= FR.BASE_OK wierszy Q1 zadania u rodzica). Wiersze Q1 = FR.get_q1_rows
  (do 24/klasę, tylko bloki TEST, sha w FROZEN1). Kopie: tylko SILNE (gate_cos >= 0,60); słabe (Falcon3) = „warstwy pokrewne”, opis.
POMIAR (jak A3, przez StreamerL): zero-ablacja ostatniego tokenu na wejściu down_proj; d_full = zmiana marginesu; a = człon bezpośredni
  z zamrożonym mianownikiem normy końcowej (FR.direct_a); r = 1 − mean_klasy(d_full)/mean_klasy(a).
S1 ZNAK (H2) na d_full (znak a tylko opisowo): para (komórka, kopia) „nieokreślona”, gdy |d_kopii| < SIGN_MIN=0,05; jednostka = neuron
  rodzica (głos większości określonych par; remis -> nieokreślony). REPLICATES: udział >= 0,9; NOT_REPLICATED: górna granica CI
  Clopper–Pearson < 0,9; inaczej INCONCLUSIVE; UNDERPOWERED < 5 neuronów określonych.
S2 KOMPENSACJA (H3): komórki z |a_rodzic| >= 0,3 i |a_kopia| >= 0,3 (jak A3 primary); FR.corr_tests: surowa (null par w obrębie zadania)
  i po odjęciu średniej warstwy (null zadanie × warstwa ±1). REPLICATES: obie przechodzą ORAZ Pearson >= 0,5; LAYER_ONLY: tylko surowa;
  NOT_REPLICATED: inaczej. UNDERPOWERED: < 8 komórek w warstwach z >= 2 komórkami, < 5 neuronów, < 3 zadania, lub < 200 różnych
  permutacji w obrębie zadań (iloczyn n_par_zadania!). Raport także bez warstwy przedostatniej.
KONTROLA KIERUNKU (H4, Runda 2): dobór z wag (select): w warstwie kopii j wykluczone: indeks n, kopie innych neuronów-komórek, każde
  i z |cos(gate_i, gate_rodzica)| > 0,30 lub |cos(up_i, up_rodzica)| > 0,30; okno normy ||down|| [1/3, 3]× kopii; K=3 o max cos_w
  (cos kolumny down z kolumną rodzica). Reguła projektowa B2 (z wag, przed biegiem): q = cos najlepszej / cos kopii; adekwatna q >= 0,8;
  FULL >= 8 par adekwatnych (MIN_ADEQ); WEAKENED mediana q >= 0,5; STOP -> TOO_WEAK_BY_DESIGN (kontrole nie są mierzone). Bramka pokrycia (H2 Rundy 2):
  udział komórek z >= 1 kontrolą |a| >= 0,3 (tylko a) < 0,30 -> GATE_FAIL (r kontroli nie czytane). Analiza 1:1 (najwyższy cos wśród
  |a| >= 0,3): S1 corr_ctrl (null), S2 corr_copy na tych samych komórkach, S3 gap = |r_ctrl−r_p| − |r_copy−r_p| (mediana, CI bootstrap
  po neuronach), S4 warstwowo. Werdykty Rundy 2: NO_WRITE (< 5 komórek / < 3 pary), UNDERPOWERED (< 12 komórek / < 8 par; CT_MIN_*), DIRECTION,
  LAYER_OR_DIRECTION, INHERITANCE (tylko FULL), COPY_BETTER_AT_COS<=X (tylko WEAKENED), PARTIAL. Wynik główny opisowy: krzywa dawki
  Spearman(cos_w, |r_ctrl − r_p|) na wszystkich komórkach kontrolnych z |a| >= 0,3, CI bootstrap po neuronach.
WIĄŻĄCA implementacja kontroli kierunku dla rodzin = TEN plik (reguły Rundy 2 przeniesione; R2-B1.5).
Bramka pokrycia liczona po PIERWSZYCH zadaniach dziecka obejmujących >= 8 komórek (tylko a; R3-H3); GATE_FAIL -> kontrole dalszych zadań nie są mierzone; < 8 komórek łącznie -> bramka na końcu.
Złożony werdykt Q1 (q1_combined): S1 NOT_REPLICATED -> NOT_REPLICATED; S1 UNDERPOWERED -> UNDERPOWERED; S1 INCONCLUSIVE -> INCONCLUSIVE;
S1 REPLICATES i S2 REPLICATES -> REPLICATES; S1 REPLICATES i S2 LAYER_ONLY -> LAYER_ONLY; S1 REPLICATES i S2 NOT_REPLICATED/UNDERPOWERED -> SIGN_ONLY.
Znak: para nieokreślona, gdy |d_kopii| < 0,05 LUB |d_rodzica| < 0,05 (R2-H1); neuron zgodny, gdy WSZYSTKIE określone pary zgodne (R2-B1.1).
Bramka jakości bazowej: wiersze FIT, rodzic I dziecko osobno (R2-B1.4).
Progi tu = PROPOZYCJA do preregu (PREREG_<para>.md wiąże; zmiana progu = zmiana stałej + nowe FROZEN).
"""
import sys,os,json,time,argparse
import numpy as np,torch
from atlas import heavy_F_common as FC
from atlas import heavy_F_run as FR
from atlas.heavy_common import save,load,log
from atlas.todo_common import Ckpt
K_Q1=14;TH=0.3;SIGN_MIN=0.05;IN_MAX=0.30;NORM_F=3.0;K_CTRL=3;Q_ADEQ=0.8;Q_STOP=0.5;MIN_ADEQ=8;GATE=0.30   # R2-B1.5: FULL >= 8 par adekwatnych (prereg)
MIN_CELLS=8;MIN_NEURONS=5;MIN_TASKS=3;MIN_PERMS=200   # Q1 S2 UNDERPOWERED (prereg)
CT_MIN_CELLS=12;CT_MIN_PAIRS=8;NOWRITE_CELLS=5;NOWRITE_PAIRS=3   # kontrola kierunku: UNDERPOWERED < 12 komórek / < 8 par, NO_WRITE < 5 / < 3 (prereg)
PAIR_LAYER={'Falcon3':{l:(l+1 if l%2==1 else l-1) for l in range(9,19)}}   # R2-B1.10: struktura par rodzica Falcon3 (9<->10 ... 17<->18)
def parse(nm):l,n=map(int,nm[1:].split('|')[0].split('N'));return l,n
# ------------------------------------------------------------------ etap q1atlas
def q1atlas(pair,O,ck):
    from atlas import stream_atlas as SA
    from atlas.heavy_I_common import HELD_CONTRAST
    parent=FC.PAIRS[pair][0];tag='_atlasF_Q1';af=O/f'{parent}{tag}.json'
    if not ck.done('q1atlas'):
        FR.require_freeze(pair,1);FR.ram_wait(tag='przesiew Q1 rodzica');FC.install();FR.install_bos(pair)
        SA.CONTRAST=dict(HELD_CONTRAST);SA.OUT=O;SA.main(parent,str(K_Q1),str(FC.N_CTRL_ATLAS),str(FC.PER_TASK),tag,'hash','3')
        ck.put('q1atlas',dict(file=os.path.relpath(af,FC.ROOT),sha256=FC.sha_file(af)))
    return load(af)
# ------------------------------------------------------------------ etap select (tylko wagi)
def unit(M,axis):return M/np.maximum(np.linalg.norm(M,axis=axis,keepdims=True),1e-12)
def choose(down_c,gate_c,up_c,pcol,pgate,pup,n,excl,pgate_pair=None):
    """Runda 2 bez bloków szerokości: down_c (d,ff) warstwy kopii; pcol/pgate/pup rodzica; n = indeks kopii."""
    ff=down_c.shape[1];cosw=unit(down_c,0).T@unit(pcol[:,None],0)[:,0];cg=unit(gate_c,1)@unit(pgate,0);cu=unit(up_c,1)@unit(pup,0)
    nrm=np.linalg.norm(down_c,axis=0);ok=np.ones(ff,bool);ok[[j for j in set(excl)|{n} if 0<=j<ff]]=False
    lin=(np.abs(cg)>IN_MAX)|(np.abs(cu)>IN_MAX)
    if pgate_pair is not None:lin|=np.abs(unit(gate_c,1)@unit(pgate_pair,0))>IN_MAX   # Falcon3: rodowód przez warstwę-parę rodzica
    ok&=~lin;cn=nrm[n];nok=(nrm>=cn/NORM_F)&(nrm<=cn*NORM_F)
    order=np.argsort(-cosw);pick=[int(j) for j in order if ok[j] and nok[j]][:K_CTRL];relaxed=len(pick)<K_CTRL
    if relaxed:pick+=[int(j) for j in order if ok[j] and j not in pick][:K_CTRL-len(pick)]
    return dict(copy_cos_w=float(cosw[n]),copy_cos_gate=float(cg[n]),copy_cos_up=float(cu[n]),n_lineage_excluded_by_input=int(lin.sum()),
        top_cos_nonlineage=float(cosw[ok].max()) if ok.any() else None,top_cos_in_norm=float(cosw[ok&nok].max()) if (ok&nok).any() else None,
        controls=[dict(index=j,cos_w=float(cosw[j]),norm_ratio=float(nrm[j]/cn),cos_gate=float(cg[j]),cos_up=float(cu[j]),norm_relaxed=bool(relaxed and not nok[j])) for j in pick])
def design(pairs):
    qs=[]
    for p in pairs:
        m=[c['cos_w'] for c in p['controls']];p['q']=float(max(m)/p['copy_cos_w']) if m and p['copy_cos_w']>0 else 0.0;qs.append(p['q'])
    nad=int(sum(q>=Q_ADEQ for q in qs));med=float(np.median(qs)) if qs else 0.0
    return dict(status='FULL' if nad>=MIN_ADEQ else ('WEAKENED' if med>=Q_STOP else 'STOP'),n_pairs=len(qs),n_adequate=nad,median_q=med,
                q_adeq=Q_ADEQ,q_stop=Q_STOP,min_adequate=MIN_ADEQ)
def select(pair,O):
    DF=O/'comp_design.json'
    if DF.exists():
        D=load(DF);s=D.pop('sha256');assert FC.sha_obj(D)==s,'comp_design zmieniony';log('comp_design już zamrożony',s);D['sha256']=s;return D
    M=FC.load_map(pair);A=load(O/f'{FC.PAIRS[pair][0]}_atlasF_Q1.json');sp=load(O/'screen_parent.json')
    if not A:raise SystemExit('REFUSE: brak przesiewu Q1 (etap q1atlas)')
    neur={}
    for k,v in A['results'].items():
        if FC.confirmed_entry(v):t,nm,_=k.split('|');l,n=parse(nm);neur.setdefault((l,n),set()).add(t)
    for v in (sp or {}).get('results',{}).values():
        if v['confirmed']:neur.setdefault((v['layer'],v['neuron']),set()).add(v['task'])
    excluded=[f'L{l}N{n}' for (l,n) in neur if not FC.comp_eligible(M,l)]
    neur={k:v for k,v in neur.items() if FC.comp_eligible(M,k[0]) and FC.child_layers(M,k[0])}
    from atlas.heavy_F_common import RawW
    from atlas.heavy_F_predict import full
    Wp=RawW(FC.PAIRS[pair][0]);Wc=RawW(FC.PAIRS[pair][1]);pairs=[];PD={}
    bylayer={}
    for (l,n) in neur:
        for j in FC.child_layers(M,l):bylayer.setdefault(j,[]).append((l,n))
    for j in sorted(bylayer):
        FR.ram_wait(need=3,tag=f'wagi kopii L{j}')
        dc=full(Wc,f'model.layers.{j}.mlp.down_proj.weight').numpy();gc=full(Wc,f'model.layers.{j}.mlp.gate_proj.weight').numpy();uc=full(Wc,f'model.layers.{j}.mlp.up_proj.weight').numpy()
        for (l,n) in bylayer[j]:
            if l not in PD:PD.clear();PD[l]=full(Wp,f'model.layers.{l}.mlp.down_proj.weight').numpy()
            pg=Wp.row(f'model.layers.{l}.mlp.gate_proj.weight',n).numpy();pu=Wp.row(f'model.layers.{l}.mlp.up_proj.weight',n).numpy()
            ex=[nn for (ll,nn) in bylayer[j]]
            pl2=PAIR_LAYER.get(pair,{}).get(l);pgp=Wp.row(f'model.layers.{pl2}.mlp.gate_proj.weight',n).numpy() if pl2 is not None else None
            r=choose(dc,gc,uc,PD[l][:,n],pg,pu,n,ex,pgp);r['pair_layer_excluded']=pl2
            pairs.append(dict(parent=f'L{l}N{n}',copy=f'L{j}N{n}',l=l,n=n,j=j,tasks=sorted(neur[(l,n)]),penultimate=bool(l==M['LA']-2 or j==M['LB']-2),
                              deepest=j==FC.deepest(M,l),**r))
        del dc,gc,uc;log('kontrole kierunku: warstwa kopii',j)
    cnt={}
    for p in pairs:
        for c in p['controls']:cnt[(p['j'],c['index'])]=cnt.get((p['j'],c['index']),0)+1
    D=dict(pair=pair,map_sha=M['sha'],q1_atlas_sha=FC.sha_file(O/f'{FC.PAIRS[pair][0]}_atlasF_Q1.json'),
           screen_parent_sha=FC.sha_file(O/'screen_parent.json') if sp else None,neurons=[f'L{l}N{n}' for l,n in sorted(neur)],excluded_last_layer=excluded,
           pairs=pairs,design=design(pairs),duplicates=[f'L{j}N{i}' for (j,i),c in cnt.items() if c>1],
           constants=dict(TH=TH,SIGN_MIN=SIGN_MIN,IN_MAX=IN_MAX,NORM_F=NORM_F,K_CTRL=K_CTRL,Q_ADEQ=Q_ADEQ,Q_STOP=Q_STOP,MIN_ADEQ=MIN_ADEQ,GATE=GATE),
           code=FR.sha_code(('heavy_F_comp.py','heavy_F_run.py','heavy_F_common.py')),frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    s=FC.sha_obj(D);D['sha256']=s;save(DF,D);update_ready(pair,'comp_design_sha256',s)
    log('comp_design',s,'neuronów',len(neur),'par',len(pairs),'projekt',D['design']);return D
def update_ready(pair,key,val):
    f=FC.FAM/'READY.json';R=load(f,{}) or {};R.setdefault(key,{})[pair]=val;save(f,R)
# ------------------------------------------------------------------ etap run
def load_design(O):
    D=load(O/'comp_design.json')
    if not D:raise SystemExit('REFUSE: brak comp_design.json (etap select)')
    s=D.pop('sha256')
    if FC.sha_obj(D)!=s:raise SystemExit('REFUSE: comp_design zmieniony po zamrożeniu')
    return D,s
def measure(model,rows,groups,O,tag,sig):
    """groups: [(task,label,l,n)] -> per label: d_full i a per wiersz zadania (+ klasa); zapis comp_meas_<tag>.json (atomowy)."""
    f=O/f'comp_meas_{tag}.json';res=load(f)
    if res and res.get('sig')==sig:log('pomiar gotowy',f.name);return res
    S=FR.streamer(model);V=[(t,lab,{l:[n]}) for t,lab,l,n in groups];cap={}
    for _,_,l,n in groups:cap.setdefault(l,[])
    for _,_,l,n in groups:
        if n not in cap[l]:cap[l].append(n)
    R=FR.stream(S,rows,V,cap=cap,CK=O/f'comp_{tag}.partial.pt',sig=sig);out=dict(sig=sig,model=model,labels={},base={},seconds=R['seconds'])
    for t in sorted({r['task'] for r in rows}):
        ii=[i for i,r in enumerate(rows) if r['task']==t];out['base'][t]=[float(x) for x in R['m'][(t,'base')][ii]]
    a_cache={}
    for t,lab,l,n in groups:
        ii=[i for i,r in enumerate(rows) if r['task']==t]
        if (l,n) not in a_cache:a_cache[(l,n)]=FR.direct_a(S,rows,R,l,n,cap[l].index(n))
        out['labels'][f'{t}||{lab}']=dict(l=l,n=n,task=t,d=[float(x) for x in (R['m'][(t,lab)][ii]-R['m'][(t,'base')][ii])],a=[float(x) for x in a_cache[(l,n)][ii]],
                                         cls=[rows[i]['cls'] for i in ii])
    save(f,out);(O/f'comp_{tag}.partial.pt').unlink(missing_ok=True);return out
def run(pair,O,role):
    D,dsha=load_design(O);rows=FR.get_q1_rows(FC.PAIRS[pair][0],pair);rs=FR.rows_sha(rows);F1=FR.require_freeze(pair,1)
    if F1 and F1.get('q1_rows_sha')!=rs:raise SystemExit('REFUSE: wiersze Q1 != FROZEN1')
    model=FC.PAIRS[pair][0 if role=='parent' else 1];qf=O/f'comp_fitq_{role}.json'
    if role=='parent':
        if not qf.exists():
            FR.ram_wait(tag='Q1 FIT rodzic');fit,_,_=FR.get_rows(model,pair);save(qf,FR.fit_quality(FR.streamer(model),fit,CK=O/f'comp_fitq_{role}.partial.pt'))
        G=[(t,p['parent'],p['l'],p['n']) for p in D['pairs'] for t in p['tasks']]
        G=list(dict.fromkeys(G));FR.ram_wait(tag='Q1 rodzic')
        return measure(model,rows,G,O,'parent',dict(d=dsha,rs=rs,n=len(G)))
    F2=FR.require_freeze(pair,2)
    if F2 and F2.get('comp_design.json')!=FC.sha_file(O/'comp_design.json'):raise SystemExit('REFUSE: comp_design != FROZEN2')
    if not (O/'comp_meas_parent.json').exists():raise SystemExit('REFUSE: najpierw run --model parent')
    if not qf.exists():
        FR.ram_wait(tag='Q1 FIT dziecko');fit,_,_=FR.get_rows(model,pair);save(qf,FR.fit_quality(FR.streamer(model),fit,CK=O/f'comp_fitq_{role}.partial.pt'))
    tasks=[t for t in __import__('atlas.heavy_I_common',fromlist=['x']).HELDOUT if any(t in p['tasks'] for p in D['pairs'])]
    def groups(ts,with_ctrl):
        G=[]
        for p in D['pairs']:
            for t in p['tasks']:
                if t not in ts:continue
                G.append((t,'copy|'+p['copy'],p['j'],p['n']))
                if with_ctrl:
                    for c in p['controls']:G.append((t,f'ctrl|{p["copy"]}|L{p["j"]}N{c["index"]}',p['j'],c['index']))
        return list(dict.fromkeys(G))
    ctrl_on=D['design']['status']!='STOP';FR.ram_wait(tag='Q1 dziecko')
    # R3-H3: bramka pokrycia po PIERWSZYCH zadaniach obejmujących łącznie >= GATE_MIN_CELLS komórek rodzica; gdy całość ma mniej -> bramka na końcu
    Pm=load(O/'comp_meas_parent.json');cnt=cells_per_task(D,Pm);k=0;acc=0
    while k<len(tasks) and acc<GATE_MIN_CELLS:acc+=cnt.get(tasks[k],0);k+=1
    pre=tasks[:k];post=tasks[k:]
    first=measure(model,rows,groups(pre,ctrl_on),O,'child_first',dict(d=dsha,rs=rs,t=pre))
    gf=O/'comp_gate.json'
    if ctrl_on and not gf.exists():save(gf,dict(coverage_gate(D,Pm,first,pre),cells_needed=GATE_MIN_CELLS,at_end=not post))
    g=load(gf) or dict(result='NO_CONTROLS')
    rest=measure(model,rows,groups(post,ctrl_on and g.get('result')=='PASS'),O,'child_rest',dict(d=dsha,rs=rs,t=post,g=g.get('result')))
    out=dict(first,labels={**first['labels'],**rest['labels']},base={**first['base'],**rest['base']});save(O/'comp_meas_child.json',out);return out
GATE_MIN_CELLS=8
def cells_per_task(D,Pm):
    c={}
    for p in D['pairs']:
        for t in p['tasks']:
            pe=Pm['labels'].get(f'{t}||{p["parent"]}')
            if pe:c[t]=c.get(t,0)+sum(abs(x['a'])>=TH for x in cls_means(pe,FR.Q1_MIN_ROWS).values())
    return c
def coverage_gate(D,Pm,Cm,tasks):
    """bramka pokrycia (Runda 2 H2): tylko a (bez d_full/r); udział komórek pierwszego zadania z >= 1 kontrolą |a| >= 0,3."""
    hit=tot=0
    for p in D['pairs']:
        for t in p['tasks']:
            if t not in tasks:continue
            pe=Pm['labels'].get(f'{t}||{p["parent"]}')
            if not pe:continue
            for c,x in cls_means(pe,FR.Q1_MIN_ROWS).items():
                if abs(x['a'])<TH:continue
                tot+=1;ok=False
                for ctl in p['controls']:
                    ke=Cm['labels'].get(f'{t}||ctrl|{p["copy"]}|L{p["j"]}N{ctl["index"]}')
                    kc=ke and cls_means(ke,FR.Q1_MIN_ROWS).get(c)
                    if kc and abs(kc['a'])>=TH:ok=True;break
                hit+=ok
    sh=hit/max(1,tot);return dict(tasks=tasks,cells=tot,covered=hit,share=sh,threshold=GATE,result='PASS' if sh>=GATE else 'GATE_FAIL',t=time.strftime('%Y-%m-%d %H:%M:%S'))
# ------------------------------------------------------------------ etap analyze
def cls_means(e,min_rows):
    by={}
    for c,d,a in zip(e['cls'],e['d'],e['a']):by.setdefault(c,[]).append((d,a))
    return {c:dict(d=float(np.mean([x[0] for x in v])),a=float(np.mean([x[1] for x in v])),n=len(v)) for c,v in by.items() if len(v)>=min_rows}
def rr(x):return None if x['a']==0 else 1-x['d']/x['a']
def n_perms(inc):
    from math import factorial
    tp={}
    for x in inc:tp.setdefault(x['task'],set()).add(x['pair'])
    p=1
    for v in tp.values():p*=factorial(len(v))
    return p
def s2_verdict(T,inc):
    lay={};[lay.setdefault(x['layer'],[]).append(1) for x in inc];n_eff=sum(len(v) for v in lay.values() if len(v)>=2);np_=n_perms(inc)
    if n_eff<MIN_CELLS or T['n_neurons']<MIN_NEURONS or T['n_tasks']<MIN_TASKS or np_<MIN_PERMS:v='UNDERPOWERED'
    else:
        raw=bool(T['within_task_pass'] and T['pearson']>=0.5);lay=bool(T['layer']['passes'] and T['layer']['pearson_demeaned']>=0.5)   # R2-B1.2: oba progi
        v='REPLICATES' if raw and lay else ('LAYER_ONLY' if raw else 'NOT_REPLICATED')
    return dict(verdict=v,n_cells_layers_ge2=n_eff,n_permutations=np_)
def analyze(pair,O,NP=10000):
    D,dsha=load_design(O);Pm=load(O/'comp_meas_parent.json');Cm=load(O/'comp_meas_child.json')
    if not Pm or not Cm:raise SystemExit('REFUSE: brak pomiarów')
    qp=load(O/'comp_fitq_parent.json') or {};qc=load(O/'comp_fitq_child.json') or {}
    if not qp or not qc:raise SystemExit('REFUSE: brak bramki jakości bazowej FIT (rodzic/dziecko)')
    ok_t=dict(parent=qp,child=qc);good={t for t in qp if qp[t]['ok'] and qc.get(t,{}).get('ok')}
    cells=[];signs=[];ctrl_cells=[]
    for p in D['pairs']:
        for t in p['tasks']:
            if t not in good:continue
            pe=Pm['labels'].get(f'{t}||{p["parent"]}');ce=Cm['labels'].get(f'{t}||copy|{p["copy"]}')
            if not pe or not ce:continue
            pc=cls_means(pe,FR.Q1_MIN_ROWS);cc=cls_means(ce,FR.Q1_MIN_ROWS)
            for c,x in pc.items():
                if abs(x['a'])<TH or c not in cc:continue
                y=cc[c];st=None if (abs(y['d'])<SIGN_MIN or abs(x['d'])<SIGN_MIN) else bool(np.sign(y['d'])==np.sign(x['d']))
                signs.append(dict(neuron=p['parent'],copy=p['copy'],task=t,cls=c,state=st,sign_a_agree=bool(np.sign(y['a'])==np.sign(x['a']))))
                cell=dict(pair=p['parent']+'>'+p['copy'],neuron=p['parent'],copy=p['copy'],task=t,cls=c,layer=p['j'],penultimate=p['penultimate'],deepest=p['deepest'],
                          a_parent=x['a'],a_copy=y['a'],d_parent=x['d'],d_copy=y['d'],r_parent=rr(x),r_copy=rr(y),included=bool(abs(y['a'])>=TH),cos_copy=p['copy_cos_w'])
                cells.append(cell)
                for ctl in p['controls']:
                    ke=Cm['labels'].get(f'{t}||ctrl|{p["copy"]}|L{p["j"]}N{ctl["index"]}')
                    if not ke:continue
                    kc=cls_means(ke,FR.Q1_MIN_ROWS).get(c)
                    if kc:ctrl_cells.append(dict(cell,ctrl=ctl['index'],cos=ctl['cos_w'],a_ctrl=kc['a'],r_ctrl=rr(kc),ok=bool(abs(kc['a'])>=TH)))
    # S1 znak (jednostka = neuron rodzica)
    byn={}
    for s in signs:
        if s['state'] is not None:byn.setdefault(s['neuron'],[]).append(s['state'])
    votes=[all(v) for v in byn.values()];k=int(sum(votes));n=len(votes);ci=FC.clopper_pearson(k,n)   # R2-B1.1: zgodny gdy WSZYSTKIE określone pary zgodne
    S1=dict(neurons_determined=n,agree=k,share=k/n if n else None,ci95=ci,pairs_total=len(signs),pairs_undetermined=sum(s['state'] is None for s in signs),
            sign_a_agree_descriptive=float(np.mean([s['sign_a_agree'] for s in signs])) if signs else None,
            verdict='UNDERPOWERED' if n<MIN_NEURONS else ('REPLICATES' if k/n>=0.9 else ('NOT_REPLICATED' if ci[1]<0.9 else 'INCONCLUSIVE')))
    inc=[x for x in cells if x['included'] and x['r_parent'] is not None and x['r_copy'] is not None]
    S2=dict(n=len(inc))
    if len(inc)>=3:
        S2['all']=FR.corr_tests(inc,NP=NP);S2['all'].update(s2_verdict(S2['all'],inc))
        inc2=[x for x in inc if not x['penultimate']]
        S2['without_penultimate']=FR.corr_tests(inc2,NP=NP) if len(inc2)>=3 else None
        if S2['without_penultimate']:S2['without_penultimate'].update(s2_verdict(S2['without_penultimate'],inc2))
        S2['verdict']=S2['all']['verdict']
    else:S2['verdict']='UNDERPOWERED'
    CT=control_analysis(D,inc,ctrl_cells,NP,gate=load(O/'comp_gate.json'))
    out=dict(pair=pair,design_sha=dsha,base_quality=ok_t,tasks_ok=sorted(good),n_cells=len(cells),S1_sign=S1,S2_compensation=S2,write_direction_control=CT,
             q1_verdict=q1_combined(S1['verdict'],S2['verdict']),q1_parts=f"S1 {S1['verdict']} / S2 {S2['verdict']} / kierunek {CT['verdict']}",cells=cells,signs=signs,finished=time.strftime('%Y-%m-%d %H:%M:%S'),
             note='miara A3 na zadaniach Testu I — nie replikacja A3 na zadaniach A3; porównanie z Qwen tylko opisowo')
    save(O/'result_comp.json',out);log('Q1',pair,out['q1_verdict']);return out
def q1_combined(s1,s2):
    if s1=='NOT_REPLICATED':return 'NOT_REPLICATED'
    if s1 in('UNDERPOWERED','INCONCLUSIVE'):return s1
    return {'REPLICATES':'REPLICATES','LAYER_ONLY':'LAYER_ONLY'}.get(s2,'SIGN_ONLY')
def control_analysis(D,inc,ctrl_cells,NP,gate=None):
    from scipy.stats import spearmanr
    if D['design']['status']=='STOP':return dict(verdict='TOO_WEAK_BY_DESIGN',design=D['design'])
    key=lambda x:(x['pair'],x['task'],x['cls'])
    incs={key(x) for x in inc};cov={}
    for c in ctrl_cells:
        if key(c) in incs:cov[key(c)]=cov.get(key(c),False) or c['ok']
    share=sum(cov.values())/max(1,len(incs));G=gate or dict(share=share,threshold=GATE,result='PASS' if share>=GATE else 'GATE_FAIL')
    if G['result']=='GATE_FAIL':return dict(verdict='GATE_FAIL',gate=G,design=D['design'])
    best={}
    for c in ctrl_cells:
        if c['ok'] and c['r_ctrl'] is not None and key(c) in incs and (key(c) not in best or c['cos']>best[key(c)]['cos']):best[key(c)]=c
    adeq={p['parent']+'>'+p['copy'] for p in D['pairs'] if p.get('q',0)>=Q_ADEQ}
    U=[c for c in best.values() if D['design']['status']!='FULL' or c['pair'] in adeq]
    allc=[c for c in ctrl_cells if c['ok'] and c['r_ctrl'] is not None]
    dose=None
    if len(allc)>=5:
        x=np.array([c['cos'] for c in allc]);y=np.array([abs(c['r_ctrl']-c['r_parent']) for c in allc]);rho=float(spearmanr(x,y).statistic)
        units=sorted({c['neuron'] for c in allc});ix={u:[i for i,c in enumerate(allc) if c['neuron']==u] for u in units};rng=np.random.default_rng(1118);bs=[]
        for _ in range(2000):
            ii=np.concatenate([ix[u] for u in rng.choice(units,len(units))])
            if len(set(ii))>3:bs.append(spearmanr(x[ii],y[ii]).statistic)
        dose=dict(spearman=rho,ci95=[float(np.nanpercentile(bs,2.5)),float(np.nanpercentile(bs,97.5))] if bs else None,n=len(allc))
    npairs=len({c['pair'] for c in U})
    if len(U)<NOWRITE_CELLS or npairs<NOWRITE_PAIRS:return dict(verdict='NO_WRITE',n=len(U),pairs=npairs,gate=G,dose=dose,design=D['design'])
    if len(U)<CT_MIN_CELLS or npairs<CT_MIN_PAIRS:return dict(verdict='UNDERPOWERED',n=len(U),pairs=npairs,gate=G,dose=dose,design=D['design'])
    ctrl_inc=[dict(c,pair=c['pair']+'#ctrl') for c in U]
    S1=FR.corr_tests(ctrl_inc,NP=NP,key_r=('r_parent','r_ctrl'));S2=FR.corr_tests(U,NP=NP)
    gap=np.array([abs(c['r_ctrl']-c['r_parent'])-abs(c['r_copy']-c['r_parent']) for c in U]);units=sorted({c['neuron'] for c in U})
    ix={u:[i for i,c in enumerate(U) if c['neuron']==u] for u in units};rng=np.random.default_rng(20261118);bs=[np.median(gap[np.concatenate([ix[u] for u in rng.choice(units,len(units))])]) for _ in range(2000)]
    gci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
    s1p=S1['within_task_pass'];s4=S1['layer']['passes'];cc,cs=S1['pearson'],S2['pearson'];X=max(c['cos'] for c in U)
    if s1p and cc>=cs-0.10 and gci[1]<=0.05:v='DIRECTION' if s4 else 'LAYER_OR_DIRECTION'
    elif gci[0]>0 and ((not s1p) or cc<=cs-0.30):v='INHERITANCE' if D['design']['status']=='FULL' else f'COPY_BETTER_AT_COS<={X:.2f}'
    else:v='PARTIAL'
    return dict(verdict=v,n=len(U),pairs=npairs,S1_ctrl=S1,S2_copy_same=S2,S3_gap=dict(median=float(np.median(gap)),ci95=gci),S4_layer_pass=s4,gate=G,dose=dose,design=D['design'])
def main(argv):
    ap=argparse.ArgumentParser();ap.add_argument('pair');ap.add_argument('stage',choices=['q1atlas','select','run','analyze']);ap.add_argument('--model',choices=['parent','child'])
    a=ap.parse_args(argv);FR.lowprio(2);O=FR.outdir(a.pair);ck=Ckpt(O/'comp_ckpt.json',meta=dict(pair=a.pair,smoke=FR.SMOKE))
    if a.stage=='q1atlas':return q1atlas(a.pair,O,ck)
    if a.stage=='select':return select(a.pair,O)
    if a.stage=='run':return run(a.pair,O,a.model or 'parent')
    return analyze(a.pair,O)
if __name__=='__main__':
    sys.path.insert(0,str(FC.ROOT));main(sys.argv[1:])

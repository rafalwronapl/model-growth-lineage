"""FAMILIES, etap PROGNOZA (zamrożona; 0 forwardów DZIECKA) — wzór atlas/heavy_I_predict.py, para z analysis/families_20261118.
Użycie: python -m atlas.heavy_F_predict <Falcon3|Yi|SOLAR>        (SMOKE=1 -> out_<para>_smoke)

1. Wiersze Testu I (FC.rows, tokenizer rodzica); rows_sha == dry_F_common.json[para] (asercja; inna wartość -> odmowa).
2. Atlas RODZICA na zadaniach held-out: atlas.stream_atlas.main BEZ zmian (K=4, 5 kontroli, 48 FIT + 48 TEST, battery 3, hash),
   przez FC.install() (StreamerL); SA.CONTRAST/OUT podmienione na held-out / out_<para>/. Wznowienie przez partial.pt stream_atlas.
3. Reguła prognozy (PREREG_<para>.md §2–3): każdy wpis rodzica spełniający FC.confirmed() (JEDNA reguła; ta sama co w atlasie) na
   zadaniu t -> (neuron dziecka, t, znak) dla WSZYSTKICH kopii z mapy dus_map (FC.load_map: silne i słabe, słabe z flagą).
   Wariant główny (a): slot = NAJGŁĘBSZA silna kopia (primary=True); wariant (b): wszystkie kopie (primary=False, slot='other'/'weak').
   Znak = znak efektu rodzica (gałąź klasy -> klasa dominująca, eval_cls; jak heavy_I_predict H1). Warstwy rodzica bez kopii
   (missing_parent) -> 'lost' (bez prognozy, raportowane).
4. Q2 z wag (przed dzieckiem): FC.which_copy_rules dla wpisów w warstwach z >= 2 silnymi kopiami: NAJGŁĘBSZA vs MAX cos(gate[n]).
5. Kontrole dziecka z wag (seed): na prognozę 4 neurony dopasowane ||w_down|| w tej samej warstwie dziecka, pozycyjne
   (ten sam indeks, warstwa ±1, bez innych prognoz), na (zadanie, warstwa dziecka) 10 losowych. Kontroli „twin” brak (szerokość
   rodzica = dziecka). Opisowo: cos(gate), cos(up), cos(down) rodzic vs kopia z z-score wobec 200 losowych indeksów warstwy.
   Wagi czytane bez mmap (seek/read; os error 1455 przy pełnym RAM).
Wyjście: out_<para>/prediction.json (+ prediction.sha256); sha = sha kanonicznego JSON bez pola sha256. Nigdy nie nadpisywane.
Checkpoint: out_<para>/predict_ckpt.json (Ckpt, atomowy). BelowNormal, 2 wątki, strażnik RAM (F_RAM_MIN_GB, domyślnie 6).
"""
import sys,os,re,json,time
import numpy as np,torch
from atlas import heavy_F_common as FC
from atlas import heavy_F_run as FR
from atlas.heavy_common import save,load,log
from atlas.todo_common import Ckpt
CODE=('heavy_F_common.py','heavy_F_run.py','heavy_F_predict.py','heavy_F_test.py','stream_atlas.py','stream_atlas_llama.py','tasks.py','stream_redundancy.py','heavy_I_common.py','todo_common.py')
CRITERIA=dict(
 rule='FC.confirmed() (stream_atlas w.196-201) — ta sama dla atlasu rodzica, atlasu dziecka, ablacji bezpośredniej prognoz i kontroli',
 precision='odsetek prognoz głównych (najglębsza kopia) spełniających FC.confirmed() w ablacji bezpośredniej w dziecku (wiersze TEST zadania; '
           'gałąź klasy -> wiersze eval_cls), ctrl_max = max |średni efekt| 10 losowych kontroli tej (zadanie, warstwa dziecka); CI Clopper–Pearson',
 sign='odsetek prognoz (wszystkich zmierzonych kopii) ze znakiem efektu = znak rodzica; CI Clopper–Pearson',
 recall='|P ∩ C| / |C|, C = wpisy potwierdzone w NIEZALEŻNYM atlasie dziecka (te same wiersze), P = prognozy główne; też dowolna kopia',
 controls_rate='ta sama reguła na kontrolach (dopasowane ||w_down||, pozycyjne, losowe z leave-one-out pulą ctrl_max) — opis porównawczy',
 q3='TYLKO OPISOWO (PREREG §3): progi 0,8 / 0,6 / 0,9 przy |C|>=8 jako odniesienie, bez werdyktu',
 q2='OPISOWO (R2-H2): wiąże wyłącznie heavy_F_screen child; reguła FR.q2_summary (CI Clopper–Pearson: POPARTA dolna > 0,5 i ponad linią położenia; OBALONA górna < 0,7)',
 q3_states='stan każdego P: confirmed_in_C / candidate_C_unconfirmed / outside_C_candidates; C\\P wg przyczyny: unreachable_by_map / ancestor_not_candidate / ancestor_candidate_unconfirmed; zgodność klasy dominującej rodzic-dziecko; rangi przodków (FR.rank_of, ancestor_scores.npz)',
)
def parse(nm):l,n=map(int,re.match(r'L(\d+)N(\d+)',nm).groups());return l,n
def full(W,k):
    """cały tensor bez mmap (seek/read)."""
    f,base,v=W.k[k];dt,sz=FC._DT[v['dtype']];n=int(np.prod(v['shape']))
    with open(f,'rb') as h:h.seek(base+v['data_offsets'][0]);buf=bytearray(h.read(sz*n))
    return torch.frombuffer(buf,dtype=dt).float().reshape(v['shape']).clone()
def atlas_entries(a):
    conf=[];cands=[]
    for k,v in a['results'].items():
        t,nm,src=k.split('|');l,n=parse(nm)
        pooled=bool(abs(v['effect'])>=0.25 and abs(v['effect'])>=10*v['ctrl_max'] and v['sign_agree']>=0.8)
        bc=v.get('by_class',{});dc=None if pooled or not bc else max(bc,key=lambda c:abs(bc[c]))
        eff=v['effect'] if dc is None else bc[dc]
        rec=dict(task=t,parent=nm,src=src,l=l,n=n,effect=eff,eval_cls=dc,pooled_effect=v['effect'],sign_agree=v['sign_agree'],ctrl_max=v['ctrl_max'],
                 confirmed=FC.confirmed_entry(v),atlas_flag=v['confirmed'])
        assert rec['confirmed']==bool(v['confirmed']),('FC.confirmed != stream_atlas confirmed',k)
        (conf if rec['confirmed'] else cands).append(rec)
    return conf,cands
def run_parent_atlas(pair,O,ck):
    from atlas import stream_atlas as SA
    parent=FC.PAIRS[pair][0];SA.CONTRAST=dict(__import__('atlas.heavy_I_common',fromlist=['x']).HELD_CONTRAST);SA.OUT=O;tag='_atlasF';af=O/f'{parent}{tag}.json'
    if not ck.done('atlas_parent'):
        FR.ram_wait(tag='atlas rodzica');FR.require_freeze(pair,1);FC.install();FR.install_bos(pair);t0=time.time()
        SA.main(parent,str(FC.K),str(FC.N_CTRL_ATLAS),str(FC.PER_TASK),tag,'hash','3')
        a=load(af);assert a and a.get('battery_version')==3,'brak atlasu rodzica'
        ck.put('atlas_parent',dict(file=os.path.relpath(af,FC.ROOT),sha256=FC.sha_file(af),seconds=time.time()-t0,atlas_seconds=a['seconds']))
    a=load(af);assert FC.sha_file(af)==ck.data['steps']['atlas_parent']['sha256'],'atlas rodzica zmieniony'
    assert all(v['shared_blocks']==[] for v in a['split_info'].values()),'FIT/TEST współdzielą bloki'
    return a
def build_predictions(M,conf,cands):
    preds=[];sec=[];lost=[]
    for c in conf+cands:
        s=1 if c['effect']>0 else -1;cs=M['copies'].get(c['l'],[]);dp=FC.deepest(M,c['l'])
        if not cs:
            if c['confirmed']:lost.append(dict(task=c['task'],parent=c['parent']))
            continue
        for cp in cs:
            j=cp['child'];slot='deepest' if j==dp else ('weak' if cp['weak'] else 'other')
            p=dict(task=c['task'],parent=c['parent'],parent_effect=c['effect'],parent_src=c['src'],eval_cls=c['eval_cls'],child=f'L{j}N{c["n"]}',cl=j,cn=c['n'],
                   pl=c['l'],slot=slot,gate_cos_layer=cp['gate_cos'],weak=cp['weak'],sign=s,n_strong_copies=len(FC.child_layers(M,c['l'])))
            if c['confirmed']:(preds if slot=='deepest' else sec).append(dict(p,primary=slot=='deepest'))
            else:sec.append(dict(p,primary=False,slot='unconfirmed_'+slot))
    seen=set();preds=[p for p in preds if not ((p['task'],p['child']) in seen or seen.add((p['task'],p['child'])))]
    return preds,sec,lost
def falcon_pair_related(M,j1,j2):
    """Falcon3: warstwy dziecka j1, j2 pochodzą z warstw rodzica tworzących parę (9<->10 ... 17<->18) albo są warstwami pokrewnymi."""
    from atlas.heavy_F_comp import PAIR_LAYER
    par={c['child']:l for l,v in M['copies'].items() for c in v};a,b=par.get(j1),par.get(j2)
    return a is not None and b is not None and PAIR_LAYER['Falcon3'].get(a)==b
def weights_step(pair,M,preds,sec,LB):
    from atlas.heavy_F_common import RawW
    Wp=RawW(FC.PAIRS[pair][0]);Wc=RawW(FC.PAIRS[pair][1]);wres={};ctrl={};cells={};byl={};PD={}
    allp={(p['task'],p['cl'],p['cn']) for p in preds+sec if p['primary'] or p['slot'] in ('other','weak')}
    for p in preds+sec:byl.setdefault(p['cl'],[]).append(p)
    for cl in sorted(byl):
        FR.ram_wait(need=2,tag=f'wagi warstwy {cl}')
        dw=full(Wc,f'model.layers.{cl}.mlp.down_proj.weight');ff=dw.shape[1];wn=dw.norm(dim=0)
        rg=np.random.default_rng(1811*1000+cl);null_idx=rg.choice(ff,min(200,ff-1),replace=False)
        for p in byl[cl]:
            n=p['cn'];r={}
            for nm,key in (('gate','gate_proj'),('up','up_proj')):
                a_=Wp.row(f'model.layers.{p["pl"]}.mlp.{key}.weight',n);B=torch.stack([Wc.row(f'model.layers.{cl}.mlp.{key}.weight',int(j)) for j in list(null_idx)+[n]])
                cs=(B@a_)/(B.norm(dim=-1)*a_.norm()+1e-12);nl=cs[:-1].numpy();r[nm]=dict(cos=float(cs[-1]),z=float((cs[-1]-nl.mean())/(nl.std()+1e-12)))
            if p['pl'] not in PD:PD.clear();PD[p['pl']]=full(Wp,f'model.layers.{p["pl"]}.mlp.down_proj.weight')
            dp_=PD[p['pl']][:,n]
            cs=(dw.T@dp_)/(wn*dp_.norm()+1e-12);nl=cs[null_idx].numpy();r['down']=dict(cos=float(cs[n]),z=float((cs[n]-nl.mean())/(nl.std()+1e-12)))
            wres[f"{p['task']}|{p['child']}|{p['slot']}"]=r
        for p in [q for q in byl[cl] if q['primary'] or q['slot'] in ('other','weak')]:
            n=p['cn'];dist=np.abs(np.log(wn.numpy()/float(wn[n])));ex=[q[2] for q in allp if q[1]==cl]+[n];dist[ex]=np.inf
            match=[int(j) for j in np.argsort(dist)[:4]]
            pos=[f'L{x}N{n}' for x in (cl-1,cl+1) if 0<=x<LB and (p['task'],x,n) not in allp]
            if pair=='Falcon3':pos=[x for x in pos if not falcon_pair_related(M,cl,int(x[1:].split('N')[0]))]   # R2-B1.10: pozycyjna ±1 w warstwie-parze nie jest nullem
            ctrl[f"{p['task']}|{p['child']}"]=dict(matched=[f'L{cl}N{j}' for j in match],position=pos)
            key=f"{p['task']}|L{cl}"
            if key not in cells:
                rg2=np.random.default_rng(int(FC.sha_obj(['F-rand',pair,p['task'],cl])[:8],16));pool=np.setdiff1d(np.arange(ff),np.array(ex+match))
                cells[key]=[f'L{cl}N{int(j)}' for j in rg2.choice(pool,10,replace=False)]
        del dw;log('wagi warstwa',cl)
    return wres,ctrl,cells
def load_scores(f):
    z=np.load(f);out={}
    for k in z.files:t,kind=k.split('__');out.setdefault(t,{'con':None})[kind]=z[k]
    return out
def main(pair):
    assert pair in FC.PAIRS,pair;FR.lowprio(2);O=FR.outdir(pair);PF=O/'prediction.json'
    if PF.exists():
        P=load(PF);s=P.pop('sha256');assert FC.sha_obj(P)==s,'prediction.json istnieje, ale sha się nie zgadza!'
        log('prognoza już zamrożona',s);P['sha256']=s;return P
    parent,child=FC.PAIRS[pair]
    child_out=[f for f in O.glob(f'{child}*') if f.suffix in('.json','.pt')]
    if child_out:raise SystemExit(f'REFUSE: w {O} są już pliki dziecka {child_out} — prognoza musi poprzedzać forwardy dziecka')
    M=FC.load_map(pair);ck=Ckpt(O/'predict_ckpt.json',meta=dict(pair=pair,parent=parent,child=child,smoke=SMOKE_(),map_sha=M['sha']))
    fit,test,info=FR.get_rows(parent,pair);rs=FR.check_rows(pair,fit,test)
    if not ck.done('rows'):ck.put('rows',dict(rows_sha=rs,split_info=info))
    assert ck.data['steps']['rows']['rows_sha']==rs,'wiersze zmieniły się między biegami'
    a=run_parent_atlas(pair,O,ck);conf,cands=atlas_entries(a)
    preds,sec,lost=build_predictions(M,conf,cands)
    q2cells=sorted({(c['l'],c['n']) for c in conf if len(FC.child_layers(M,c['l']))>=2})
    if not ck.done('q2_rules'):ck.put('q2_rules',dict(rules=FC.which_copy_rules(pair,M,q2cells)))
    if not ck.done('weights'):
        wres,ctrl,cells=weights_step(pair,M,preds,sec,M['LB']);ck.put('weights',dict(weights=wres,controls=ctrl,random_cells=cells))
    sf=O/'ancestor_scores.npz'
    if not ck.done('scores'):
        from atlas.heavy_I_common import HELD_CONTRAST
        FR.ram_wait(tag='rangi przodków');sc=FR.atlas_scores(FR.streamer(parent),fit,dict(HELD_CONTRAST))
        tmp=O/'ancestor_scores.tmp.npz';np.savez_compressed(tmp,**{f'{t}__{k}':v for t,d in sc.items() for k,v in d.items() if v is not None});os.replace(tmp,sf)
        ck.put('scores',dict(file=sf.name,sha256=FC.sha_file(sf)))
    assert FC.sha_file(sf)==ck.data['steps']['scores']['sha256'],'ancestor_scores zmienione'
    SCo=load_scores(sf)
    for p in preds+sec:p['parent_rank']=FR.rank_of(SCo,p['task'],p['pl'],p['cn'])
    W=ck.data['steps']['weights']
    for p in preds+sec:p['weights']=W['weights'].get(f"{p['task']}|{p['child']}|{p['slot']}")
    P=dict(test=f'FAMILIES {pair}: atlas rodzica -> prognoza wszystkich kopii głębokości',pair=pair,parent=parent,child=child,smoke=bool(SMOKE_()),
           map=dict(file=f'dus_map_{pair}.json',sha256=M['sha'],copies={str(k):v for k,v in M['copies'].items()},new_layers=M['new_layers'],missing_parent=M['missing_parent'],
                    dup_layers_strong=FC.dup_layers(M)),
           rows=dict(per_task=FC.PER_TASK,battery=3,split_mode='hash',rng=11,rows_sha=rs,split_info=info),
           atlas_parent=ck.data['steps']['atlas_parent'],ancestor_scores=ck.data['steps']['scores'],n_confirmed_parent=len(conf),n_primary=len(preds),predictions=preds,secondary=sec,lost=lost,
           q2_rules=ck.data['steps']['q2_rules']['rules'],controls=W['controls'],random_cells=W['random_cells'],criteria=CRITERIA,
           code=FR.sha_code(CODE),frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'),child_forwards=0,verdict=f'frozen ({len(preds)} prognoz głównych)')
    s=FC.sha_obj(P);P['sha256']=s;save(PF,P);(O/'prediction.sha256').write_text(s+'\n')
    log('PROGNOZA ZAMROŻONA',s,'główne',len(preds),'wtórne',len(sec),'utracone',len(lost),'q2',len(P['q2_rules']));return P
def SMOKE_():return FR.SMOKE
if __name__=='__main__':
    sys.path.insert(0,str(FC.ROOT));main(sys.argv[1])

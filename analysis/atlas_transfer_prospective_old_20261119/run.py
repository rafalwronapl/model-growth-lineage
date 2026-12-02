"""Bieg testu prospektywnego (PREREG.md v2.1, FROZEN.json). Kontrakt R2.3: dobór = select.select, reguły = analyze.confirmed /
confirmed_robust (bez kopii); wariant ablacji dołącza w warstwie swojego neuronu (test_equiv.py); checkpoint po KAŻDEJ warstwie
(atomowo, tmp -> os.replace); surowe marginesy per wiersz zapisywane (raw_*.npz) PRZED agregacją; wznowienie z checkpointu;
BelowNormal, bez okna (start: pythonw / Start-Process -WindowStyle Hidden); limit RAM (start dopiero przy RAM_MIN_GB wolnego,
w trakcie pauza z checkpointem gdy < RAM_PAUSE_GB); plik STOP w katalogu biegu = zapis checkpointu i wyjście.

Użycie:  python run.py <pair> <stage>     pair = Qwen2.5 | Qwen3      stage = parent | freeze | child | parentR | freezeR | childR | all
         DRY=1 python run.py <pair> dry  (sam tokenizer: wiersze, digesty, mapy, budowa pred na danych syntetycznych)
Etapy N: parent (przesiew 1 + dobór + ablacja rodzica + rekordy) -> freeze (pred_<pair>_N.json + FROZEN_pred) -> child (przesiew dziecka
K=4 = atlas C, ablacja: kandydaci+5 kontroli natywnych, sloty old/twin/joint, 10 losowych/zadanie) -> child_<pair>_N.json.
Etapy R (tylko Qwen2.5, warunek: ancestor_ranks/result.json z control_ok): parentR -> freezeR -> childR (stare zadania testu I).
Etap dziecka odmawia startu bez FROZEN_pred_<pair>_<arm>.json zgodnego z sha(units) (analyze.units_sha)."""
import os,sys,json,time,hashlib,random
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT));os.chdir(ROOT)
import numpy as np,importlib.util
def _load(name,fn):   # import po ścieżce: lokalny select.py nie może przesłonić modułu standardowego 'select'
    sp=importlib.util.spec_from_file_location(name,HERE/fn);m=importlib.util.module_from_spec(sp);sys.modules[name]=m;sp.loader.exec_module(m);return m
TN=_load('tasks_new',"tasks_new.py");AN=_load('atlas_prosp_analyze',"analyze.py");SEL=_load('atlas_prosp_select',"select.py");SD=_load('atlas_prosp_select_dup',"select_dup.py")   # aneks DUP
DRY=os.environ.get('DRY')=='1'
PAIRS={'Qwen2.5':dict(parent='Qwen2.5-14B',child='Qwen2.5-32B',PL=48,CL=64,pff=13824,cff=27648),
       'Qwen3':dict(parent='Qwen3-14B',child='Qwen3-32B',PL=40,CL=64,pff=17408,cff=25600)}
NEAR={'sva_that','pronoun_his','truefalse','cmp_num'}   # PREREG §3 (cmp_num NEAR wg M3; TN.TYPE ma starszy opis)
EST_CHILD_H={'Qwen2.5':21.0,'Qwen3':31.5}               # PREREG §8 (dziecko, pełny wariant) — reguła przełączenia na REDUCED
ORDER=TN.REDUCED+[t for t in TN.FULL if t not in TN.REDUCED]   # zadania REDUCED najpierw: przełączenie tylko odcina resztę
RAM_MIN=float(os.environ.get('RAM_MIN_GB','12'));RAM_PAUSE=float(os.environ.get('RAM_PAUSE_GB','2'));THREADS=int(os.environ.get('ATLAS_THREADS','4'))
CHUNK_ROWS=int(os.environ.get('STREAM_CHUNK_ROWS','96'))
def child_layers(pair,l):
    if pair=='Qwen2.5':return [l] if l<16 else ([l,l+16] if l<32 else [l+16])
    return [l] if l<8 else ([l,l+24] if l<32 else [l+24])
def dup_layer(pair,l):return (16<=l<32) if pair=='Qwen2.5' else (8<=l<32)
def twin(pair,n):return n+13824 if pair=='Qwen2.5' else (n+17408 if n<8192 else None)
def RD(pair):d=HERE/f'run_{pair}';d.mkdir(exist_ok=True);return d
def log(pair,*a):
    s=time.strftime('%m-%d %H:%M:%S ')+' '.join(map(str,a));print(s,flush=True)
    with open(RD(pair)/'log.txt','a',encoding='utf-8') as f:f.write(s+'\n')
def jdump(p,o):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(o,indent=1,ensure_ascii=False,default=float),encoding='utf-8');os.replace(tmp,p)
def tsave(p,o):
    import torch;p=Path(p);tmp=p.with_suffix('.tmp');torch.save(o,tmp);os.replace(tmp,p)
def key(l,n):return f'L{l}N{n}'
def parse(s):l,n=s[1:].split('N');return int(l),int(n)
# ------------------------------------------------------------------ środowisko
def lowprio():
    import torch;torch.set_num_threads(THREADS);os.environ['ATLAS_THREADS']=str(THREADS)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:print('nice failed',e,flush=True)
def free_gb():
    import psutil;return psutil.virtual_memory().available/2**30
def wait_ram(pair,need):
    while free_gb()<need:log(pair,f'czekam na >= {need} GiB wolnego RAM (jest {free_gb():.1f})');time.sleep(60)
class Stop(Exception):pass
def check_frozen(pair):
    """K4: sha run.py vs FROZEN_run.json, analyze/select/tasks_new/inventory vs FROZEN.json; ALLOW_UNFROZEN=1 tylko dla testów."""
    if os.environ.get('ALLOW_UNFROZEN')=='1':log(pair,'UWAGA: ALLOW_UNFROZEN=1 (test, nie bieg właściwy)');return
    F=json.loads((HERE/'FROZEN.json').read_text(encoding='utf-8'))['files']
    for f in ('analyze.py','select.py','tasks_new.py','tasks_new_dry.json','inventory.json'):assert sha_file(HERE/f)==F[f],('zmieniony plik zamrożony',f)
    FA=json.loads((HERE/'FROZEN.json').read_text(encoding='utf-8')).get('aneksy',{}).get('DUP',{}).get('files',{})   # aneks DUP
    assert FA,'brak FROZEN.json aneksy.DUP'
    for f,h in FA.items():assert sha_file(HERE/f)==h,('zmieniony plik aneksu DUP',f)
    FR=HERE/'FROZEN_run.json';assert FR.exists(),'brak FROZEN_run.json — bieg właściwy niedozwolony'
    assert sha_file(HERE/'run.py')==json.loads(FR.read_text(encoding='utf-8'))['files']['run.py'],'run.py != FROZEN_run'
def lock(pair):
    p=RD(pair)/'LOCK'
    if p.exists():
        try:
            import psutil;pid=int(p.read_text());alive=psutil.pid_exists(pid)
        except Exception:alive=True
        assert not alive,('inny proces biegu żyje (LOCK)',p)
    p.write_text(str(os.getpid()))
def guard(pair):
    if (RD(pair)/'STOP').exists():raise Stop('STOP file')
    if free_gb()<RAM_PAUSE:
        log(pair,f'RAM < {RAM_PAUSE} GiB — pauza (checkpoint zapisany)')
        while free_gb()<RAM_PAUSE*2:
            if (RD(pair)/'STOP').exists():raise Stop('STOP file')
            time.sleep(60)
def streamer(model):
    from atlas import stream_atlas as SA
    if model.startswith('Qwen3'):
        from atlas.stream_atlas_q3 import Streamer3;return Streamer3(ROOT/'models'/model)
    return SA.Streamer(ROOT/'models'/model)
def shim(model):
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    return Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
# ------------------------------------------------------------------ wiersze (ramię N: tasks_new; ramię R: heavy_I_common)
def rows_N(sh):
    """Jak tasks_new.rows, ale zwraca też rng po select_rows (stream_atlas losuje kontrole tym samym rng — atlas dziecka natywny)."""
    from atlas import stream_atlas as SA
    SA.CONTRAST=dict(TN.NEW_CONTRAST);rr=TN.build_new(sh,TN.FULL)
    for r in rr:r['ids']=sh.ids([r['text']])[0]
    rng=np.random.default_rng(11);fit,test,info=SA.select_rows(rr,TN.PER_TASK,rng,'hash',3)
    dry=json.loads((HERE/'tasks_new_dry.json').read_text(encoding='utf-8'))
    for t in TN.FULL:
        d=hashlib.sha256(json.dumps([r['text'] for r in test if r['task']==t]).encode()).hexdigest()[:16]
        assert d==dry['Qwen2.5-14B'][t]['digest_test'],('digest TEST != tasks_new_dry.json',t)
    return fit,test,info,rng,dict(TN.NEW_CONTRAST)
def rows_R(sh):
    from atlas import heavy_I_common as IC
    fit,test,info=IC.rows(sh);A=json.load(open(ROOT/'analysis/atlas/heavy_1110/I/Qwen2.5-14B_atlasI.json',encoding='utf-8'))
    assert info==A['split_info'],'split_info != Qwen2.5-14B_atlasI.json'
    return fit,test,info,None,dict(IC.HELD_CONTRAST)
def class_rows(test):
    out={}
    for t in {r['task'] for r in test}:
        out[t]={c:(len({r['block'] for r in test if r['task']==t and r['cls']==c}),sum(r['task']==t and r['cls']==c for r in test)) for c in {r['cls'] for r in test if r['task']==t}}
    return out
# ------------------------------------------------------------------ przebieg 1 (przesiew) — ciało pętli jak stream_atlas.main
def screen(pair,S,fit,contrast,tag):
    import torch
    ff=S.cfg.intermediate_size;CK=RD(pair)/f'ck_screen_{tag}.pt';OUT=RD(pair)/f'scores_{tag}.npz'
    if OUT.exists():
        z=np.load(OUT);return {t:z[f'dla_{t}'] for t in contrast},{t:(z[f'con_{t}'] if f'con_{t}' in z else None) for t in contrast}
    gain=S.norm.weight.data;Ud={}
    for r in fit:Ud.setdefault((r['pos_id'],r['neg_id']),(S.head[r['pos_id']]-S.head[r['neg_id']])*gain)
    groups={}
    for i,r in enumerate(fit):groups.setdefault((r['task'],len(r['ids'])),[]).append(i)
    sig=dict(tag=tag,n_fit=len(fit),tasks=sorted(contrast),L=S.L,ff=ff)
    H={g:S.emb(torch.tensor([fit[i]['ids'] for i in idx])) for g,idx in groups.items()}
    DLA={t:np.zeros((S.L,ff)) for t in contrast};CA={};CN={};SQ={};S1={};SN={};WN={};l1=0
    if CK.exists():
        st=torch.load(CK,weights_only=False)
        if st['sig']==sig:H,DLA,CA,CN,SQ,S1,SN,WN=(st[k] for k in ('H','DLA','CA','CN','SQ','S1','SN','WN'));l1=st['l']+1;log(pair,'screen',tag,'wznowienie po warstwie',st['l'])
        else:log(pair,'screen',tag,'sygnatura checkpointu inna — od zera')
    t0=time.time()
    with torch.inference_mode():
        for l in range(l1,S.L):
            guard(pair)
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l;Wd=S.layer.mlp.down_proj.weight;WN[l]=Wd.norm(dim=0).double().numpy()
            for g,idx in groups.items():
                S.mode='capture';H[g]=S.step(H[g]);S.mode=None;a=S.cap;t=g[0]
                U=torch.stack([Ud[(fit[i]['pos_id'],fit[i]['neg_id'])] for i in idx]);DLA[t][l]+=(a*(U@Wd)).sum(0).double().numpy()
                for j,i in enumerate(idx):
                    k=(t,fit[i]['cls'],l);v=a[j].double().numpy();CA[k]=CA.get(k,0)+v;CN[k]=CN.get(k,0)+1
                    k2=(t,l);SQ[k2]=SQ.get(k2,0)+v**2;S1[k2]=S1.get(k2,0)+v;SN[k2]=SN.get(k2,0)+1
            tsave(CK,dict(sig=sig,l=l,H=H,DLA=DLA,CA=CA,CN=CN,SQ=SQ,S1=S1,SN=SN,WN=WN))
            log(pair,'screen',tag,'warstwa',l,f'{time.time()-t0:.0f}s')
    D={};C={}
    for t,pr in contrast.items():
        n=sum(r['task']==t for r in fit);D[t]=DLA[t]/max(n,1)
        C[t]=(np.stack([np.abs(CA[(t,pr[0],l)]/CN[(t,pr[0],l)]-CA[(t,pr[1],l)]/CN[(t,pr[1],l)])/np.sqrt(np.maximum(SQ[(t,l)]/SN[(t,l)]-(S1[(t,l)]/SN[(t,l)])**2,0)+1e-6)*WN[l]
                        for l in range(S.L)]) if pr and all((t,p,0) in CA for p in pr) else None)
    np.savez_compressed(RD(pair)/f'scores_{tag}.tmp.npz',**{f'dla_{t}':D[t].astype(np.float32) for t in D},**{f'con_{t}':C[t].astype(np.float32) for t in C if C[t] is not None})
    os.replace(RD(pair)/f'scores_{tag}.tmp.npz',OUT);CK.unlink(missing_ok=True)
    z=np.load(OUT);return {t:z[f'dla_{t}'] for t in contrast},{t:(z[f'con_{t}'] if f'con_{t}' in z else None) for t in contrast}
# ------------------------------------------------------------------ przebieg 2 (ablacja), zadanie po zadaniu, wariant od swojej warstwy
def ablate_task(pair,S,test,task,variants,tag,join_at_own_layer=True,on_layer=None):
    """variants: [(name, {layer:[neurons]})]. Zwraca surowe marginesy: dict(base=[P], name=[P]), klasy, blank. Zapis raw_<tag>_<task>.npz
    przed jakąkolwiek agregacją; checkpoint po każdej warstwie (ck_<tag>_<task>.pt)."""
    import torch
    RAW=RD(pair)/f'raw_{tag}_{task}.npz'
    if RAW.exists():
        z=np.load(RAW,allow_pickle=True);rn=[str(x) for x in z['_names']];vn=[v[0] for v in variants]
        if rn!=vn:   # ANEKS_KOLEJNOSC_20261122: ten sam zbiór wariantów, inna kolejność (remisy przy sortowaniu kandydatów po regeneracji meta) -> kolejność z raw
            assert sorted(rn)==sorted(vn),('raw: inna lista wariantów',RAW,sorted(set(rn)^set(vn))[:10])
            variants[:]=sorted(variants,key=lambda v:rn.index(v[0]));log(pair,'aneks kolejności: warianty uporządkowane wg',RAW.name)
        return {k:z[k] for k in z.files}
    idx=[i for i,r in enumerate(test) if r['task']==task];groups={}
    for i in idx:groups.setdefault(len(test[i]['ids']),[]).append(i)
    names=[v[0] for v in variants];assert len(set(names))==len(names),'duplikat nazwy wariantu'
    J=[min(z) for _,z in variants];L0=min(J) if variants else S.L
    if not join_at_own_layer:J=[L0]*len(J)
    sig=dict(tag=tag,task=task,names=names,J=J,n=len(idx))
    CK=RD(pair)/f'ck_{tag}_{task}.pt'
    H={g:S.emb(torch.tensor([test[i]['ids'] for i in ii])) for g,ii in groups.items()};ACT={g:[] for g in groups};l1=0;TM=dict(sec=0.0,rl=0)
    if CK.exists():
        st=torch.load(CK,weights_only=False)
        if st['sig']==sig:H,ACT,l1,TM=st['H'],st['ACT'],st['l']+1,st.get('TM',TM);log(pair,'ablacja',tag,task,'wznowienie po warstwie',st['l'])
        else:log(pair,'ablacja',tag,task,'sygnatura inna — od zera')
    t0=time.time()
    with torch.inference_mode():
        for l in range(l1,S.L):
            guard(pair);tl=time.time()
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l
            for g,ii in groups.items():
                P=len(ii);new=[vi for vi,j in enumerate(J) if j==l]
                if new:H[g]=torch.cat([H[g]]+[H[g][:P]]*len(new),0);ACT[g]=ACT[g]+new   # stan przed l identyczny z bazą
                x=H[g];Z=[(j+1,variants[vi][1]) for j,vi in enumerate(ACT[g])];nb=x.shape[0]//P;CB=max(1,CHUNK_ROWS//max(P,1));outs=[]
                for a in range(0,nb,CB):
                    S.zero=[(slice((j-a)*P,(j-a+1)*P),z) for j,z in Z if a<=j<a+CB];outs.append(S.step(x[a*P:min(nb,a+CB)*P]))
                S.zero=[];H[g]=torch.cat(outs,0) if len(outs)>1 else outs[0];del outs
            TM['sec']+=time.time()-tl;TM['rl']+=sum(H[g].shape[0] for g in H)
            tsave(CK,dict(sig=sig,l=l,H=H,ACT=ACT,TM=TM))
            if on_layer:on_layer(l,TM)
            if l%4==0 or l==S.L-1:log(pair,'ablacja',tag,task,'warstwa',l,f'{time.time()-t0:.0f}s')
        under=getattr(S,'_under',None);out={'base':[],'_cls':[],'_pos':[],'_neg':[]}
        for n_ in names:out[n_]=[]
        for g,ii in groups.items():
            P=len(ii);h=S.norm(H[g][:,-1]);lp=torch.log_softmax(h@S.head.T,-1)
            pid=torch.tensor([test[i]['pos_id'] for i in ii]);nid=torch.tensor([test[i]['neg_id'] for i in ii])
            for j,vi in enumerate([None]+ACT[g]):
                s=lp[j*P:(j+1)*P];m=(s.gather(1,pid[:,None])-s.gather(1,nid[:,None]))[:,0].tolist()
                out['base' if vi is None else names[vi]]+=m
            out['_cls']+=[test[i]['cls'] for i in ii];out['_pos']+=[float(lp[k,pid[k]]) for k in range(P)];out['_neg']+=[float(lp[k,nid[k]]) for k in range(P)]
    arr={k:np.array(v) for k,v in out.items()};arr['_names']=np.array(names);arr['_sec']=np.array(TM['sec']);arr['_rl']=np.array(TM['rl']);arr['_blocks']=np.array([test[i]['block'] for g,ii in groups.items() for i in ii])
    tmp=RD(pair)/f'raw_{tag}_{task}.tmp.npz';np.savez(tmp,**arr);os.replace(tmp,RAW);CK.unlink(missing_ok=True)   # surowe PRZED agregacją
    return arr
def record(raw,name,ctrl_max):
    b=raw['base'];d=raw[name]-b;cls=list(raw['_cls']);by={}
    for c,v in zip(cls,d):by.setdefault(str(c),[]).append(float(v))
    eff=float(d.mean());return dict(effect=eff,by_class={c:float(np.mean(v)) for c,v in by.items()},sign_agree=float(np.mean(np.sign(d)==np.sign(eff))),ctrl_max=float(ctrl_max))
def ctrl_stats(raw,names):
    """max |efekt ogólny| i max po klasach |efekt klasy| dla listy kontroli (parent_noise wg H5)."""
    recs=[record(raw,n,0.0) for n in names]
    return (max([abs(r['effect']) for r in recs],default=0.0),max([max(abs(v) for v in r['by_class'].values()) for r in recs],default=0.0),recs)
# ------------------------------------------------------------------ ramię N, rodzic
def parent_N(pair):
    P=PAIRS[pair];lowprio();sh=shim(P['parent']);fit,test,info,_,con=rows_N(sh)
    wait_ram(pair,RAM_MIN);S=streamer(P['parent']);assert S.cfg.intermediate_size==P['pff'] and S.L==P['PL']
    D,C=screen(pair,S,fit,con,'parentN')
    selp=RD(pair)/'selection_N.json'
    if not selp.exists():jdump(selp,{t:SEL.select(D[t],C[t],pair,t) for t in TN.FULL})
    sel=json.loads(selp.read_text(encoding='utf-8'));recs={}
    sdp=RD(pair)/'selection_Ndup.json'   # aneks DUP §3: dobór po select.select, osobny rng, poza A∪S∪kontrole
    if not sdp.exists():jdump(sdp,{t:SD.select_dup(D[t],C[t],pair,t,sel[t]) for t in TN.FULL})
    seld=json.loads(sdp.read_text(encoding='utf-8'))
    for t in ORDER:
        s=sel[t];V=[(f'A|{key(l,n)}',{l:[n]}) for l,n,_ in s['A']]+[(f'S|{key(l,n)}',{l:[n]}) for l,n,*_ in s['S']]+[(f'ctrl|q{q}|{key(l,n)}',{l:[n]}) for l,n,q in s['controls']]
        V+=[(f'D|{key(l,n)}',{l:[n]}) for l,n,_ in seld[t]['D']]   # na końcu: nie zmienia wariantów zamrożonych
        raw=ablate_task(pair,S,test,t,V,'parentN');recs[t]=raw
    jdump(RD(pair)/'parent_records_N.json',{t:aggregate_parent(sel[t],recs[t],t,pair,class_rows(test)) for t in TN.FULL})
    jdump(RD(pair)/'parent_records_Ndup.json',{t:aggregate_dup(seld[t],recs[t],t,pair,class_rows(test)) for t in TN.FULL})
    log(pair,'parent N gotowe')
def aggregate_parent(s,raw,task,pair,cr):
    inv=json.loads((HERE/'inventory.json').read_text(encoding='utf-8'))['neurons'][PAIRS[pair]['parent']];L=PAIRS[pair]['PL']
    cq={q:[n for n in raw if n.startswith(f'ctrl|q{q}|')] for q in range(4)};units=[]
    q_of=lambda l:(4*l)//L
    items=[('A',l,n,'A') for l,n,_ in s['A']]+[('S',l,n,b) for l,n,_,b,_ in s['S']]
    for stratum,l,n,band in items:
        cmx,cls_mx,_=ctrl_stats(raw,cq[q_of(l)]);rec=record(raw,f'{stratum}|{key(l,n)}',cmx)
        units.append(unit(pair,task,stratum,band,l,n,rec,cmx,cls_mx,cr,inv))
    b=raw['base'];return dict(units=units,baseline=dict(mean_margin=float(np.mean(b)),acc=float(np.mean(np.array(b)>0))),controls={q:[dict(name=n,**record(raw,n,0.0)) for n in cq[q]] for q in cq})
def aggregate_dup(sd,raw,task,pair,cr):   # aneks DUP: te same rekordy/kontrole kwartyla co A∪S
    inv=json.loads((HERE/'inventory.json').read_text(encoding='utf-8'))['neurons'][PAIRS[pair]['parent']];L=PAIRS[pair]['PL']
    cq={q:[n for n in raw if n.startswith(f'ctrl|q{q}|')] for q in range(4)};units=[]
    for l,n,_ in sd['D']:
        cmx,cls_mx,_=ctrl_stats(raw,cq[(4*l)//L]);rec=record(raw,f'D|{key(l,n)}',cmx)
        units.append(unit(pair,task,'D','D',l,n,rec,cmx,cls_mx,cr,inv))
    return dict(units=units)
def unit(pair,task,stratum,band,l,n,rec,cmx,cls_mx,cr,inv):
    from atlas import heavy_I_common as IC
    has_con=bool(TN.NEW_CONTRAST[task]) if task in TN.NEW_CONTRAST else bool(IC.HELD_CONTRAST[task])
    ev=max(rec['by_class'],key=lambda c:abs(rec['by_class'][c])) if has_con else None
    em=rec['by_class'][ev] if ev else rec['effect'];noise=cls_mx if ev else cmx
    slots=[dict(neuron=key(cl,n),slot='old',dup_index=i) for i,cl in enumerate(child_layers(pair,l))]
    tw=twin(pair,n)
    if stratum in ('A','R') and tw is not None:slots.append(dict(neuron=key(child_layers(pair,l)[0],tw),slot='twin',dup_index=0))
    rr=dict(rec)   # confirmed() na kopii rekordu z ctrl_max kwartyla
    return dict(task=task,parent_neuron=key(l,n),stratum=stratum,rank_band=band,eff=rec['effect'],eff_main=em,by_class=rec['by_class'],eval_cls=ev,
                parent_ctrl_max=cmx,parent_noise=noise,parent_confirmed=AN.confirmed(rr),parent_confirmed_robust=AN.confirmed_robust(rr,cr.get(task,{})),
                parent_sign_agree=rec['sign_agree'],has_twin=tw is not None,dup_layer=dup_layer(pair,l),previously_measured=key(l,n) in inv,
                near_far=('NEAR' if task in NEAR else 'FAR') if task in TN.NEW_CONTRAST else 'OLD',child_slots=slots)
# ------------------------------------------------------------------ zamrożenie prognoz
def freeze(pair,arm):
    pr=json.loads((RD(pair)/f'parent_records_{arm}.json').read_text(encoding='utf-8'))
    units=[u for t in pr for u in pr[t]['units']]
    pred=dict(pair=pair,arm=arm,units=units,frozen_run=sha_file(HERE/'FROZEN_run.json') if (HERE/'FROZEN_run.json').exists() else None)
    pred['sha256']=AN.units_sha(units);fp=HERE/f'FROZEN_pred_{pair}_{arm}.json'
    assert not fp.exists(),'FROZEN_pred już istnieje — nie nadpisuję'
    ca='N' if arm=='Ndup' else arm
    ch=[p.name for pat in (f'raw_child{ca}_*',f'ck_child{ca}_*',f'scores_child{ca}*',f'ck_screen_child{ca}*') for p in RD(pair).glob(pat)]
    assert not ch,('K3: istnieją już wyniki dziecka — zamrożenie po fakcie niedozwolone',ch)
    jdump(HERE/f'pred_{pair}_{arm}.json',pred);jdump(fp,dict(sha256=pred['sha256'],frozen_at=time.strftime('%Y-%m-%dT%H:%M:%S'),n_units=len(units)))
    log(pair,'FROZEN_pred',arm,pred['sha256'],len(units))
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_frozen(pair,arm):
    pred=json.loads((HERE/f'pred_{pair}_{arm}.json').read_text(encoding='utf-8'))
    fz=json.loads((HERE/f'FROZEN_pred_{pair}_{arm}.json').read_text(encoding='utf-8'))['sha256']
    assert AN.units_sha(pred['units'])==fz,'pred != FROZEN_pred';return pred
# ------------------------------------------------------------------ dziecko
def child(pair,arm):
    P=PAIRS[pair];pred=load_frozen(pair,arm);lowprio();sh=shim(P['child'])
    pdup=load_frozen(pair,'Ndup') if arm=='N' else None   # aneks DUP: wymagane FROZEN_pred_<pair>_Ndup.json
    fit,test,info,rng,con=(rows_N if arm=='N' else rows_R)(sh)
    tasks=ORDER if arm=='N' else list(con)
    wait_ram(pair,RAM_MIN);S=streamer(P['child']);ff=S.cfg.intermediate_size;assert ff==P['cff'] and S.L==P['CL']
    cand={}
    if arm=='N':   # niezależny atlas dziecka K=4 (stream_atlas: top-4 |DLA| + top-4 CON; 5 kontroli w warstwie-medianie, ten sam rng)
        D,C=screen(pair,S,fit,con,'childN')
        for t in con:
            c=set()
            for k in np.argsort(-np.abs(D[t]).ravel())[:4]:c.add(('dla',int(k//ff),int(k%ff)))
            if C[t] is not None:
                for k in np.argsort(-C[t].ravel())[:4]:c.add(('con',int(k//ff),int(k%ff)))
            cand[t]=sorted(c,key=lambda x:x[1])
        ctrl={}
        for t,cs in cand.items():
            ctrl[t]=[]
            for k in range(5):
                l=int(np.median([c[1] for c in cs]));ctrl[t].append((l,int(rng.integers(ff))))
        jdump(RD(pair)/'child_atlas_candidates.json',dict(cand=cand,ctrl=ctrl))
    meta=json.loads((RD(pair)/'child_atlas_candidates.json').read_text(encoding='utf-8')) if arm=='N' else None
    cr=class_rows(test)
    def build_V(t):
        us=[u for u in pred['units'] if u['task']==t];V=[];slotset=set()
        for u in us:
            for s_ in u['child_slots']:
                l,n=parse(s_['neuron']);nm=f"slot|{s_['neuron']}"
                if nm not in [v[0] for v in V]:V.append((nm,{l:[n]}));slotset.add((l,n))
            if u['dup_layer']:
                cl=child_layers(pair,parse(u['parent_neuron'])[0]);n=parse(u['parent_neuron'])[1];V.append((f"joint|{u['parent_neuron']}",{cl[0]:[n],cl[1]:[n]}))
        if arm=='N':
            for s_,l,n in meta['cand'][t]:
                nm=f'cand|{key(l,n)}'
                if nm not in [v[0] for v in V]:V.append((nm,{l:[n]}))
            for k,(l,n) in enumerate(meta['ctrl'][t]):V.append((f'actrl{k}|{key(l,n)}',{l:[n]}))
        rr=random.Random(int(hashlib.sha256(f'{pair}|{t}|random|20261119'.encode()).hexdigest()[:16],16))
        lays=sorted({parse(s_['neuron'])[0] for u in us for s_ in u['child_slots'] if s_['slot']=='old'});got=0
        while got<10 and lays:
            l=rr.choice(lays);n=rr.randrange(ff)
            if (l,n) in slotset or f'rand|{key(l,n)}' in [v[0] for v in V]:continue
            V.append((f'rand|{key(l,n)}',{l:[n]}));got+=1
        nmain=len(V)
        if pdup is not None:   # aneks DUP: warianty D dopisane PO wszystkich zamrożonych (rand/kontrole liczone bez nich)
            for u in [u for u in pdup['units'] if u['task']==t]:
                for s_ in u['child_slots']:
                    if s_['slot']!='old':continue
                    l,n=parse(s_['neuron']);nm=f"slot|{s_['neuron']}"
                    if nm not in [v[0] for v in V]:V.append((nm,{l:[n]}))
                cl=child_layers(pair,parse(u['parent_neuron'])[0]);n=parse(u['parent_neuron'])[1];V.append((f"joint|{u['parent_neuron']}",{cl[0]:[n],cl[1]:[n]}))
        NMAIN[t]=nmain
        return V
    NMAIN={};VS={t:build_V(t) for t in tasks};NT={t:sum(r['task']==t for r in test) for t in tasks}
    RLT={t:NT[t]*S.L+sum(NT[t]*(S.L-min(z)) for _,z in VS[t]) for t in tasks}   # wiersz×warstwy na zadanie (warianty od swojej warstwy)
    RLT_MAIN={t:NT[t]*S.L+sum(NT[t]*(S.L-min(z)) for _,z in VS[t][:NMAIN[t]]) for t in tasks}
    DEC=RD(pair)/f'decision_{arm}.json'   # K1: decyzja przeżywa restart
    dec=json.loads(DEC.read_text(encoding='utf-8')) if DEC.exists() else None
    def on_layer(l,TM):   # K2: reguła PREREG §8 — po 8 warstwach dziecka (pierwsze zadanie): czas/wiersz×warstwę × pozostałe wiersz×warstwy
        nonlocal dec
        if dec is not None or arm!='N' or l+1<8:return
        per=TM['sec']/max(TM['rl'],1);rem=sum(RLT.values())-TM['rl'];proj=(TM['sec']+per*rem)/3600
        lim=1.5*EST_CHILD_H[pair]*sum(RLT.values())/max(sum(RLT_MAIN.values()),1)   # aneks DUP: limit skalowany o warianty D
        dec=dict(after_layer=l,task=tasks[0],sec_per_rowlayer=per,projected_ablation_h=proj,limit_h=lim,task_set='REDUCED' if proj>lim else 'FULL',
                 at=time.strftime('%Y-%m-%dT%H:%M:%S'));jdump(DEC,dec);log(pair,'decyzja wykonawcza',dec)
    out=dict(measured={},atlas_C=[],atlas_C_robust=[],random=[],baseline={},task_set=(dec or {}).get('task_set','FULL'),decision=dec)
    for t in tasks:
        if dec is not None and dec['task_set']=='REDUCED' and t not in TN.REDUCED:continue
        raw=ablate_task(pair,S,test,t,VS[t],f'child{arm}',on_layer=on_layer if t==tasks[0] else None)
        if dec is not None and dec['task_set']=='REDUCED' and t not in TN.REDUCED:continue
        rnd=[n for n in raw if n.startswith('rand|')];rcm,_,rrecs=ctrl_stats(raw,rnd)
        out['random']+=[dict(task=t,name=n,**r) for n,r in zip(rnd,rrecs)]
        for nm in raw:
            if nm.startswith('slot|'):out['measured'][f"{t}|{nm[5:]}"]=record(raw,nm,rcm)
            elif nm.startswith('joint|'):out['measured'][f"{t}|joint|{nm[6:]}"]=record(raw,nm,rcm)
        if arm=='N':
            acm,_,_=ctrl_stats(raw,[n for n in raw if n.startswith('actrl')])
            for s_,l,n in meta['cand'][t]:
                r=record(raw,f'cand|{key(l,n)}',acm)
                if AN.confirmed(r):out['atlas_C'].append(f'{t}|{key(l,n)}')
                if AN.confirmed_robust(r,cr.get(t,{})):out['atlas_C_robust'].append(f'{t}|{key(l,n)}')
        b=raw['base'];out['baseline'][t]=dict(mean_margin=float(b.mean()),acc=float(np.mean(b>0)))
        out['task_set']=(dec or {}).get('task_set','FULL');out['decision']=dec
        jdump(RD(pair)/f'child_{arm}.partial.json',out)
    jdump(HERE/f'child_{pair}_{arm}.json',out);log(pair,'child',arm,'gotowe',out['task_set'])
# ------------------------------------------------------------------ ramię R (Qwen2.5)
def select_r():
    """PREREG §5: s = min(ranga |DLA|, ranga CON) z ancestor_ranks/scores.npz, s∈[5,32], po s potem |DLA| malejąco; wykluczenia (i)–(iii);
    maks. 12/zadanie; kontrole 5/kwartyl jak select.py (rng sha256('Qwen2.5|<task>|R|20261119'), poza s<=2048)."""
    AR=ROOT/'analysis/atlas_transfer_full_20261118/ancestor_ranks';res=json.loads((AR/'result.json').read_text(encoding='utf-8'))
    assert res.get('control_ok') is True,'ancestor_ranks control_ok != true -> ramię R NIEWYKONANE'
    z=np.load(AR/'scores.npz');A=json.load(open(ROOT/'analysis/atlas/heavy_1110/I/Qwen2.5-14B_atlasI.json',encoding='utf-8'))
    excl={parse(n) for t in A['candidates'] for _,n,_ in A['candidates'][t]}
    anc={parse(a) for _,_,a in json.load(open(ROOT/'analysis/atlas_transfer_full_20261118/ancestors/result.json',encoding='utf-8'))['misses']}
    invc=set(json.loads((HERE/'inventory.json').read_text(encoding='utf-8'))['neurons']['Qwen2.5-32B'])
    out={}
    for t in A['candidates']:
        d=np.abs(z[f'dla_{t}']).astype(np.float64);L,ff=d.shape;s=SEL.ranks_desc(d)
        if f'con_{t}' in z.files:s=np.minimum(s,SEL.ranks_desc(z[f'con_{t}'].astype(np.float64)))
        cand=[(int(s[l,n]),-float(d[l,n]),l,n) for l,n in zip(*np.nonzero((s>=5)&(s<=32)))]
        cand.sort();pick=[]
        for _,_,l,n in cand:
            if (l,n) in excl or (l,n) in anc:continue
            cls=child_layers('Qwen2.5',l);slots=[key(c,n) for c in cls]+[key(cls[0],n+13824)]
            if any(x in invc for x in slots):continue
            pick.append((int(l),int(n),int(s[l,n])))
            if len(pick)>=12:break
        rng=random.Random(int(hashlib.sha256(f'Qwen2.5|{t}|R|20261119'.encode()).hexdigest()[:16],16));ctrl=[];seen={(l,n) for l,n,_ in pick}
        for q in range(4):
            layers=[l for l in range(L) if (4*l)//L==q];got=0
            while got<SEL.CTRL_PER_Q:
                l=rng.choice(layers);n=rng.randrange(ff)
                if (l,n) in seen or s[l,n]<=2048:continue
                seen.add((l,n));ctrl.append((l,n,q));got+=1
        out[t]=dict(R=pick,controls=ctrl)
    return out
def parent_R():
    pair='Qwen2.5';P=PAIRS[pair];lowprio();sh=shim(P['parent']);fit,test,info,_,con=rows_R(sh)
    selp=RD(pair)/'selection_R.json'
    if not selp.exists():jdump(selp,select_r())
    sel=json.loads(selp.read_text(encoding='utf-8'));wait_ram(pair,RAM_MIN);S=streamer(P['parent']);cr=class_rows(test)
    inv=json.loads((HERE/'inventory.json').read_text(encoding='utf-8'))['neurons'][P['parent']];recs={}
    for t in sel:
        V=[(f'R|{key(l,n)}',{l:[n]}) for l,n,_ in sel[t]['R']]+[(f'ctrl|q{q}|{key(l,n)}',{l:[n]}) for l,n,q in sel[t]['controls']]
        raw=ablate_task(pair,S,test,t,V,'parentR');units=[]
        for l,n,_ in sel[t]['R']:
            cmx,cls_mx,_=ctrl_stats(raw,[x for x in raw if x.startswith(f'ctrl|q{(4*l)//P["PL"]}|')])
            units.append(unit(pair,t,'R','R',l,n,record(raw,f'R|{key(l,n)}',cmx),cmx,cls_mx,cr,inv))
        recs[t]=dict(units=units)
    jdump(RD(pair)/'parent_records_R.json',recs);log(pair,'parent R gotowe')
# ------------------------------------------------------------------ DRY (bez modelu)
def dry(pair):
    P=PAIRS[pair]
    for m in (P['parent'],P['child']):fit,test,info,rng,con=rows_N(shim(m));log(pair,'DRY wiersze OK',m,len(fit),len(test))
    rng=np.random.default_rng(0);L,ff=P['PL'],P['pff'];cr=class_rows(test)
    inv=json.loads((HERE/'inventory.json').read_text(encoding='utf-8'))['neurons'][P['parent']]
    for t in TN.FULL[:2]:
        d=rng.normal(size=(L,ff)).astype(np.float32);c=np.abs(rng.normal(size=(L,ff))).astype(np.float32) if TN.NEW_CONTRAST[t] else None
        s=SEL.select(d,c,pair,t);names=[f'A|{key(l,n)}' for l,n,_ in s['A']]+[f'S|{key(l,n)}' for l,n,*_ in s['S']]+[f'ctrl|q{q}|{key(l,n)}' for l,n,q in s['controls']]
        Pn=sum(r['task']==t for r in test);raw={'base':rng.normal(size=Pn),'_cls':np.array([r['cls'] for r in test if r['task']==t])}
        for n in names:raw[n]=raw['base']+rng.normal(0,0.001,Pn)
        raw[names[0]]=raw['base']+1.0
        agg=aggregate_parent(s,raw,t,pair,cr);u=agg['units']
        assert all(k in u[0] for k in AN.REQ_U),[k for k in AN.REQ_U if k not in u[0]]
        assert u[0]['parent_confirmed'] and not any(x['parent_confirmed'] for x in u[1:])
        for x in u:
            l=parse(x['parent_neuron'])[0];assert len([s_ for s_ in x['child_slots'] if s_['slot']=='old'])==(2 if dup_layer(pair,l) else 1)
            assert all(parse(s_['neuron'])[0]<P['CL'] and parse(s_['neuron'])[1]<P['cff'] for s_ in x['child_slots'])
        log(pair,'DRY agregacja OK',t,len(u),'jednostek; dup',sum(x['dup_layer'] for x in u),'twin',sum(any(s_['slot']=='twin' for s_ in x['child_slots']) for x in u))
    log(pair,'DRY gotowe')
if __name__=='__main__':
    pair,stage=sys.argv[1:3];assert pair in PAIRS
    if stage!='dry':check_frozen(pair);lock(pair)
    try:
        if stage=='dry':dry(pair)
        elif stage=='parent':parent_N(pair)
        elif stage=='freeze':freeze(pair,'N');freeze(pair,'Ndup')
        elif stage=='child':child(pair,'N')
        elif stage=='parentR':assert pair=='Qwen2.5';parent_R()
        elif stage=='freezeR':freeze(pair,'R')
        elif stage=='childR':child(pair,'R')
        elif stage=='all':
            parent_N(pair)
            if not (HERE/f'FROZEN_pred_{pair}_N.json').exists():freeze(pair,'N')
            if not (HERE/f'FROZEN_pred_{pair}_Ndup.json').exists():freeze(pair,'Ndup')
            child(pair,'N')
        else:raise SystemExit('nieznany etap '+stage)
    except Stop as e:log(pair,'zatrzymane:',e,'(checkpoint zapisany; wznowienie tą samą komendą)')
    finally:
        if stage!='dry':(RD(pair)/'LOCK').unlink(missing_ok=True)

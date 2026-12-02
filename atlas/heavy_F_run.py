"""FAMILIES (18.11.2026) — wspólny silnik biegów dla heavy_F_comp / heavy_F_predict / heavy_F_test / heavy_F_screen.
NIC nie uruchomiono na prawdziwych modelach przy pisaniu; testy na sucho: python -m atlas.heavy_F_selftest (syntetyczne mini-Llamy).

- lowprio(): BelowNormal + 2 wątki (ATLAS_THREADS dla stream_atlas.main).
- ram_wait(): strażnik RAM PRZED startem (czeka na >= F_RAM_MIN_GB wolnej pamięci, domyślnie 6; po F_RAM_WAIT_S -> SystemExit 3).
  ram_layer(): strażnik W TRAKCIE (przed każdą warstwą): < F_RAM_FLOOR_GB (1,5) -> czeka do F_RAM_WAIT_S, potem zapis
  checkpointu i SystemExit 3 (wznowienie od następnej warstwy). Żadnych procesów nie dotyka.
- stream(): strumień warstwa-po-warstwie przez SA.Streamer (po install() = StreamerL) na wierszach `rows`: wiersze bazowe +
  warianty zero-ablacji ostatniego tokenu (wejście down_proj; ta sama mechanika co stream_atlas/heavy_I_test.ablate),
  opcjonalnie przechwyt aktywacji bazowych (ostatni token) w warstwach `cap` i kolumn w_down; końcowy ukryty stan bazowy
  (przed normą) do członu bezpośredniego. Checkpoint co ck_every warstw (tmp -> os.replace), podpis `sig` chroni wznowienie.
- margin = logit(pos) - logit(neg) = różnica log-prob (jak stream_atlas: log_softmax różnica == różnica logitów).
- direct_a(): człon bezpośredni A3 z ZAMROŻONYM mianownikiem normy końcowej:
  a = -act_n * ((g * w_down_n) . (W_U[pos] - W_U[neg])) / sqrt(mean(h_base^2) + eps)    (decomp_pron.direct_terms)
  d_full = margin(ablacja) - margin(baza);  r = 1 - mean_klasy(d_full) / mean_klasy(a)  (A3).
- eff_stats(): efekt, sign_agree, by_class jak stream_atlas pass 2 (do JEDNEJ reguły FC.confirmed()).
- corr_tests(): testy A3 (Pearson vs null permutacji par w obrębie zadania; korelacja po odjęciu średniej warstwy vs null
  partner z tego samego zadania i warstwy +-1; bootstrap po neuronach rodzica) — kod przeniesiony z heavy_A3_comp.tests.
- q2_summary(): „która kopia przejmuje” (trzy liczby + najgłębsza vs max cos, CI Clopper–Pearson).
"""
import os,sys,json,time,hashlib
from pathlib import Path
import numpy as np,torch
from atlas import heavy_F_common as FC
from atlas.heavy_common import save,load,log
SMOKE=int(os.environ.get('SMOKE','0') or 0)
RAM_MIN_GB=float(os.environ.get('F_RAM_MIN_GB','6'));RAM_FLOOR_GB=float(os.environ.get('F_RAM_FLOOR_GB','1.5'));RAM_WAIT_S=float(os.environ.get('F_RAM_WAIT_S','1800'))
CHUNK_ROWS=int(os.environ.get('STREAM_CHUNK_ROWS','96'))
class RamLow(SystemExit):pass
class TimeLimit(SystemExit):pass
def outdir(pair):
    d=FC.FAM/(f'out_{pair}'+('_smoke' if SMOKE else ''));d.mkdir(parents=True,exist_ok=True);return d
def smoke_guard():
    if os.environ.get('F_SYNTH_ROWS') and not os.environ.get('F_MODELS_DIR'):raise SystemExit('REFUSE: F_SYNTH_ROWS tylko razem z F_MODELS_DIR (mini-modele; R3-M2)')
    """R2-B2.1: SMOKE wyłącznie na wierszach syntetycznych / mini-modelach (F_SYNTH_ROWS); na prawdziwych modelach odmowa."""
    if SMOKE and not os.environ.get('F_SYNTH_ROWS'):raise SystemExit('REFUSE: SMOKE dozwolony tylko z F_SYNTH_ROWS (mini-modele); prawdziwe modele tylko przez FROZEN1/FROZEN2')
def lowprio(threads=2):
    smoke_guard()
    threads=int(os.environ.get('F_THREADS',threads));torch.set_num_threads(threads);os.environ['ATLAS_THREADS']=str(threads)
    try:
        import psutil;psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS if os.environ.get('F_IDLE') else psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:log('nice failed',e)
def avail_gb():
    try:
        import psutil;return psutil.virtual_memory().available/2**30
    except Exception:return float('inf')
def ram_wait(need=None,tag=''):
    need=RAM_MIN_GB if need is None else min(need,RAM_MIN_GB);t0=time.time()
    while True:
        a=avail_gb()
        if a>=need:log(f'RAM ok {a:.1f} GiB >= {need} ({tag})');return a
        if time.time()-t0>RAM_WAIT_S:raise RamLow(3)
        log(f'RAM guard: {a:.1f} GiB < {need} GiB, czekam ({tag})');time.sleep(30)
def ram_layer(on_fail):
    """zwraca sekundy czekania (nie wliczane do licznika czasu liczenia)."""
    t0=time.time()
    while avail_gb()<RAM_FLOOR_GB:
        if time.time()-t0>RAM_WAIT_S:
            on_fail();log('RAM guard: checkpoint zapisany, wyjście 3 (wznowienie od następnej warstwy)');raise RamLow(3)
        time.sleep(30)
    return time.time()-t0
class ComputeClock:
    """R3-H1: licznik czasu LICZENIA (sumowany po warstwach, bez czekania na RAM, uśpienia i przerw między uruchomieniami),
    trwały w pliku JSON (wznowienie kontynuuje sumę)."""
    def __init__(s,path,limit_s):
        s.path=Path(path);s.limit=float(limit_s);s.used=float((load(s.path,{}) or {}).get('used_s',0.0))
    def add(s,dt):
        s.used+=dt;save(s.path,dict(used_s=s.used,limit_s=s.limit,t=time.strftime('%Y-%m-%d %H:%M:%S')))
    def exceeded(s):return s.used>=s.limit
def atomic_torch(obj,path):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');torch.save(obj,tmp);os.replace(tmp,path)
def sha_code(names):return {f:FC.sha_file(FC.ROOT/'atlas'/f) for f in names}
# ------------------------------------------------------------------ wiersze, BOS, bramka jakości bazowej
BOS_PAIRS={'SOLAR'}            # recenzja H5: Mistral/SOLAR tokenizer domyślnie dodaje BOS -> pomiar z BOS (id doklejany ręcznie,
                               # omija różnicę 'legacy' Mistral vs SOLAR); Yi/Falcon3 domyślnie bez BOS -> bez zmian
Q1_PER_CLASS=24;Q1_MIN_ROWS=8;Q1_MAX_PER_TASK=400   # recenzja B1: osobne wiersze Q1 (do 24/klasę, tylko bloki TEST)
BASE_OK=0.60                   # recenzja H5: zadanie wchodzi do Q1/Q2, gdy margines bazowy > 0 w >= 60% wierszy FIT (PROPOZYCJA, wiąże prereg)
def make_shim(tok,pair):
    from atlas.stream_redundancy import Shim
    if pair not in BOS_PAIRS:return Shim(tok)
    bos=tok.bos_token_id;assert bos is not None,'brak bos_token_id'
    class ShimBOS(Shim):
        def ids(s,texts):return [[bos]+x for x in Shim.ids(s,texts)]
    return ShimBOS(tok)
def install_bos(pair):
    """stream_atlas.main buduje własny Shim -> dla par z BOS podmiana klasy w module (tylko ids; token_id bez zmian)."""
    from atlas import stream_atlas as SA
    if pair in BOS_PAIRS:
        from transformers import AutoTokenizer
        base=SA.Shim
        class _S(base):
            def ids(s,texts):return [[s.tok.bos_token_id]+x for x in base.ids(s,texts)]
        SA.Shim=_S
def get_rows(model_name,pair=None):
    """rows Testu I (FC.rows) z tokenizerem modelu (+BOS dla BOS_PAIRS); F_SYNTH_ROWS=<json> -> wiersze syntetyczne (selftest)."""
    sp=os.environ.get('F_SYNTH_ROWS')
    if sp:
        d=json.load(open(sp,encoding='utf-8'));return d['fit'],d['test'],d['info']
    from transformers import AutoTokenizer
    return FC.rows(make_shim(AutoTokenizer.from_pretrained(str(FC.model_dir(model_name))),pair))
def get_q1_rows(model_name,pair=None):
    """wiersze Q1: build(v3) z większą pulą, tylko r['split']=='TEST' (bloki rozłączne z FIT atlasu), kolejność po sha tekstu,
    do Q1_PER_CLASS na (zadanie, klasa). Syntetycznie: F_SYNTH_ROWS['q1'] (albo test)."""
    sp=os.environ.get('F_SYNTH_ROWS')
    if sp:
        d=json.load(open(sp,encoding='utf-8'));return d.get('q1',d['test'])
    from transformers import AutoTokenizer
    from atlas import stream_atlas as SA
    from atlas.tasks import build
    from atlas.heavy_I_common import HELDOUT,HELD_CONTRAST
    SA.CONTRAST=dict(HELD_CONTRAST);sh=make_shim(AutoTokenizer.from_pretrained(str(FC.model_dir(model_name))),pair)
    rr=[r for r in build(sh,max_per_task=Q1_MAX_PER_TASK,tasks=HELDOUT,version=3) if r.get('split')=='TEST']
    rr.sort(key=lambda r:(r['task'],r['cls'],hashlib.sha256(r['text'].encode()).hexdigest()));out=[];cnt={}
    for r in rr:
        k=(r['task'],r['cls'])
        if cnt.get(k,0)<Q1_PER_CLASS:cnt[k]=cnt.get(k,0)+1;r['ids']=sh.ids([r['text']])[0];out.append(r)
    return out
def rows_sha(fit,test=()):return FC.sha_obj([(r['task'],r['text'],r['ids'],r['pos_id'],r.get('neg_id')) for r in list(fit)+list(test)])
def frozen_rows_sha(pair):
    d=load(FC.FAM/'dry_F_common.json',{}) or {};return (d.get(pair) or {}).get('tok',{}).get('rows_sha')
def check_rows(pair,fit,test):
    """rows_sha musi = dry_F_common (bez BOS) albo = FROZEN1_<para>.json (z BOS / po freeze 1)."""
    s=rows_sha(fit,test);f1=load(FC.FAM/f'FROZEN1_{pair}.json',{}) or {}
    if pair in BOS_PAIRS and not os.environ.get('F_SYNTH_ROWS'):
        bos=(load(FC.FAM/f'rows_bos_{pair}.json',{}) or {}).get('rows_sha_bos')   # definicja z prefreeze1_light: sha_obj(listy ids z BOS, fit+test)
        sb=FC.sha_obj([r['ids'] for r in list(fit)+list(test)])
        if not bos or sb!=bos:raise SystemExit(f'REFUSE: rows_sha_bos {sb} != rows_bos_{pair}.json ({bos})')
    ok={frozen_rows_sha(pair) if pair not in BOS_PAIRS else None,f1.get('rows_sha')}-{None}
    if ok and s not in ok and not os.environ.get('F_SYNTH_ROWS'):raise SystemExit(f'REFUSE: rows_sha {s} nie jest zamrożony ({ok})')
    return s
def base_quality(rows,m_base):
    """udział wierszy z marginesem bazowym > 0 per zadanie; ok = >= BASE_OK."""
    q={}
    for i,r in enumerate(rows):q.setdefault(r['task'],[]).append(m_base[i]>0)
    return {t:dict(share=float(np.mean(v)),n=len(v),ok=bool(np.mean(v)>=BASE_OK)) for t,v in q.items()}
# ------------------------------------------------------------------ streamer
def streamer(model_name):
    from atlas import stream_atlas as SA
    FC.install();return SA.Streamer(FC.model_dir(model_name))
def _stream_once(S,rows,V,cap=None,CK=None,sig=None,chunk_rows=None,ck_every=4,clock=None):
    """V=[(task,label,{l:[n]})] warianty zero-ablacji (ostatni token) na wierszach rows (tylko wiersze swojego zadania).
    cap={l: [n,...] | None} -> przechwyt aktywacji bazowych (wejście down_proj, ostatni token) w warstwie l (None = cała szerokość)
    oraz kolumn w_down (tylko dla listy). Zwraca dict(m={(task,label): np.array(N) NaN poza zadaniem}, acts={l:Tensor(N,k)},
    cols={l:{n:Tensor(d)}}, hb=Tensor(N,d) baza przed normą, seconds)."""
    cap=dict(cap or {});chunk_rows=chunk_rows or CHUNK_ROWS;N=len(rows)
    tg={}
    for i,r in enumerate(rows):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    zl=[l for _,_,z in V for l in z];L0=min(zl) if zl else S.L
    ff=S.cfg.intermediate_size;d=S.cfg.hidden_size
    st=dict(H=None,VS={},l=-1,A={l:torch.zeros(N,ff if ns is None else len(ns)) for l,ns in cap.items()},C={})
    if CK is not None and Path(CK).exists():
        try:
            o=torch.load(CK,weights_only=False)
            if o.get('sig')==sig:st=o;log('resume stream after layer',o['l'])
            else:log('partial signature mismatch -> start over')
        except Exception as e:log('partial unreadable -> start over',repr(e))
    if st['H'] is None:st['H']={g:S.emb(torch.tensor([rows[i]['ids'] for i in idx])) for g,idx in tg.items()}
    H,VS,A,C=st['H'],st['VS'],st['A'],st['C']
    def ck(l):
        if CK is not None:atomic_torch(dict(H=H,VS=VS,l=l,A=A,C=C,sig=sig),CK)
    t0=time.time()
    with torch.inference_mode():
        for l in range(st['l']+1,S.L):
            ram_layer(lambda:ck(l-1))
            if clock is not None and clock.exceeded():ck(l-1);log('LIMIT CZASU LICZENIA: checkpoint zapisany');raise TimeLimit(4)
            tl=time.time()
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l
            if l in cap and cap[l] is not None:C[l]={n:S.layer.mlp.down_proj.weight[:,n].clone() for n in cap[l]}
            for g,idx in tg.items():
                x=H[g];P=len(idx)
                if l==L0:VS[g]=[vi for vi,(t,_,_) in enumerate(V) if t==g[0]];x=torch.cat([x]*(1+len(VS[g])),0)
                Z=[((j+1),V[vi][2]) for j,vi in enumerate(VS.get(g,[]))] if l>=L0 else []
                nb=x.shape[0]//P;CB=max(1,int(chunk_rows//max(P,1)));outs=[]
                for a in range(0,nb,CB):
                    S.zero=[(slice((j-a)*P,(j-a+1)*P),z) for j,z in Z if a<=j<a+CB];S.mode='capture' if (l in cap and a==0) else None
                    outs.append(S.step(x[a*P:min(nb,a+CB)*P]))
                    if S.mode=='capture':
                        c=S.cap[:P];A[l][idx]=c if cap[l] is None else c[:,cap[l]]
                    S.mode=None
                H[g]=torch.cat(outs,0) if len(outs)>1 else outs[0];S.zero=[];del outs
            if clock is not None:clock.add(time.time()-tl)
            if l%ck_every==ck_every-1 or l==S.L-1:ck(l)
            if l%8==0:log('stream layer',l,f'{time.time()-t0:.0f}s')
        M={};hb=torch.zeros(N,d)
        for g,idx in tg.items():
            P=len(idx);h=H[g][:,-1];hb[idx]=h[:P];hn=S.norm(h)
            du=torch.stack([S.head[rows[i]['pos_id']]-S.head[rows[i]['neg_id']] for i in idx])
            for j,vi in enumerate([None]+VS.get(g,[])):
                m=(hn[j*P:(j+1)*P]*du).sum(-1);key=(g[0],'base' if vi is None else V[vi][1])
                arr=M.setdefault(key,np.full(N,np.nan));arr[idx]=m.double().numpy()
    return dict(m=M,acts=A,cols=C,hb=hb,seconds=time.time()-t0)
RAM_BUDGET_GB=float(os.environ.get('F_RAM_BUDGET_GB','4'));MEM_FACTOR=3.0   # R2-B3: stan + pośrednie MLP/attn ~3x stanu
def mem_estimate(S,rows,V):
    """bajty stanu ukrytego na zadanie: (1+warianty zadania) * wiersze * tokeny * d * 4 * MEM_FACTOR."""
    d=S.cfg.hidden_size;per={}
    for r in rows:per.setdefault(r['task'],[0,0]);per[r['task']][0]+=1;per[r['task']][1]=max(per[r['task']][1],len(r['ids']))
    nv={};[nv.__setitem__(t,nv.get(t,0)+1) for t,_,_ in V]
    return {t:dict(rows=n,T=T,variants=nv.get(t,0),bytes_per_variant=n*T*d*4*MEM_FACTOR,bytes_base=n*T*d*4*MEM_FACTOR) for t,(n,T) in per.items()}
def plan_batches(S,rows,V,budget_gb=None,groups=None):
    """R2-B3: dzieli V na partie, by suma po zadaniach (1+warianty)*koszt <= budżet; odmowa, gdy sama baza zadań > budżet.
    groups (R3-H1): lista list wariantów w kolejności PRIORYTETU; grupa (kandydaci + kontrole jednej (warstwa, zadanie)) nigdy nie jest
    dzielona między partie. Bez groups każdy wariant = osobna grupa."""
    groups=groups if groups is not None else [[v] for v in V];V=[v for g in groups for v in g]
    budget=(budget_gb or RAM_BUDGET_GB)*2**30;E=mem_estimate(S,rows,V);base=sum(e['bytes_base'] for e in E.values())
    if base>budget:raise SystemExit(f'REFUSE: sama baza wierszy {base/2**30:.2f} GiB > budżet {budget/2**30:.2f} GiB (F_RAM_BUDGET_GB)')
    batches=[];cur=[];used=base
    for g in groups:
        c=sum(E[v[0]]['bytes_per_variant'] for v in g)
        if base+c>budget:raise SystemExit(f'REFUSE: grupa wariantów (zadanie {g[0][0]}) nie mieści się w budżecie')
        if used+c>budget and cur:batches.append(cur);cur=[];used=base
        cur.extend(g);used+=c
    if cur or not batches:batches.append(cur)
    return batches,dict(n_batches=len(batches),budget_gb=budget/2**30,base_gb=base/2**30,per_task=E)
def stream(S,rows,V,cap=None,CK=None,sig=None,chunk_rows=None,ck_every=4,budget_gb=None,clock=None,groups=None):
    """strumień w PARTIACH wariantów (R2-B3). Przechwyt (cap) tylko w partii 0; marginesy bazowe identyczne we wszystkich partiach
    (asercja). Gotowe partie zapisywane (<CK>.bN.done.pt) i pomijane przy wznowieniu."""
    batches,info=plan_batches(S,rows,V,budget_gb,groups);log('partie wariantów',info['n_batches'],f"budżet {info['budget_gb']:.1f} GiB, baza {info['base_gb']:.2f} GiB")
    out=None;t0=time.time()
    for bi,Vb in enumerate(batches):
        dn=Path(str(CK)+f'.b{bi}.done.pt') if CK is not None else None
        if dn is not None and dn.exists():
            o=torch.load(dn,weights_only=False)
            if o.get('sig')==sig:R=o['R'];log('partia gotowa',bi);out=_merge(out,R);continue
        try:R=_stream_once(S,rows,Vb,cap=cap if bi==0 else None,CK=Path(str(CK)+f'.b{bi}') if CK is not None else None,sig=dict(sig=sig,b=bi) if sig is not None else None,
                       chunk_rows=chunk_rows,ck_every=ck_every,clock=clock)
        except TimeLimit:
            if out is None:raise
            skipped=[v[1] for b in batches[bi:] for v in b]
            out['seconds']=time.time()-t0;out['batches']=dict(n=info['n_batches'],done=bi,budget_gb=info['budget_gb'])
            out['partial']=dict(status='PARTIAL',done_batches=bi,total_batches=len(batches),skipped_variants=len(skipped),skipped=skipped);return out
        if dn is not None:atomic_torch(dict(R=R,sig=sig),dn);Path(str(CK)+f'.b{bi}').unlink(missing_ok=True)
        out=_merge(out,R)
    if CK is not None:
        for bi in range(len(batches)):Path(str(CK)+f'.b{bi}.done.pt').unlink(missing_ok=True)
    out['seconds']=time.time()-t0;out['batches']=dict(n=info['n_batches'],done=len(batches),budget_gb=info['budget_gb']);out['partial']=None;return out
def _merge(out,R):
    if out is None:return dict(R)
    for k,v in R['m'].items():
        if k[1]=='base' and k in out['m']:
            a,b=out['m'][k],v;mk=~np.isnan(a);assert np.allclose(a[mk],b[mk],atol=1e-4),'margines bazowy różni się między partiami'
        else:out['m'][k]=v
    return out
def direct_a(S,rows,R,l,n,col_index):
    """człon bezpośredni (zamrożony mianownik normy końcowej) per wiersz; NaN-y tam, gdzie brak akt."""
    act=R['acts'][l][:,col_index];w=R['cols'][l][n];g=S.norm.weight.detach();eps=getattr(S.norm,'variance_epsilon',getattr(S.norm,'eps',1e-6))
    du=torch.stack([S.head[r['pos_id']]-S.head[r['neg_id']] for r in rows]);hb=R['hb']
    with torch.inference_mode():return (-act*((g*w)[None]*du).sum(-1)*torch.rsqrt(hb.pow(2).mean(-1)+eps)).double().numpy()
def eff_stats(dd,cls):
    """jak stream_atlas pass 2: efekt (średnia), sign_agree, by_class."""
    dd=np.asarray(dd,float);eff=float(dd.mean());by={}
    for c,v in zip(cls,dd):by.setdefault(c,[]).append(v)
    return dict(effect=eff,sign_agree=float(np.mean(np.sign(dd)==np.sign(eff))),by_class={c:float(np.mean(v)) for c,v in by.items()})
def entry(dd,cls,ctrl_effects):
    e=eff_stats(dd,cls);e['ctrl_max']=float(max([abs(c) for c in ctrl_effects],default=0.0));e['confirmed']=FC.confirmed_entry(e);return e
# ------------------------------------------------------------------ statystyka A3 (przeniesione z heavy_A3_comp.tests)
def corr_tests(inc,NP=10000,seed=20261109,key_r=('r_parent','r_copy')):
    """inc: [dict(pair, neuron, task, cls, layer, r_parent, r_copy)]; pair = jednostka permutacji (rodzic->kopia/kontrola),
    neuron = jednostka bootstrapu (neuron rodzica), layer = warstwa kopii (odjęcie średniej warstwy)."""
    from scipy.stats import pearsonr,spearmanr
    kp,kc=key_r;rp=np.array([x[kp] for x in inc],float);rc=np.array([x[kc] for x in inc],float)
    pc=lambda a,b:float(pearsonr(a,b)[0]) if len(a)>2 and np.std(a)>0 and np.std(b)>0 else 0.0
    obs=pc(rp,rc);obs_s=float(spearmanr(rp,rc)[0]) if len(rp)>2 else 0.0
    rng=np.random.default_rng(seed);where={(x['task'],x['pair'],x['cls']):i for i,x in enumerate(inc)};strat={};tp={}
    for i,x in enumerate(inc):
        strat.setdefault((x['task'],x['cls']),[]).append(i);L=tp.setdefault(x['task'],[])
        if x['pair'] not in L:L.append(x['pair'])
    null=[]
    for _ in range(NP):
        pm={t:dict(zip(ps,rng.permutation(ps))) for t,ps in tp.items()};perm=[]
        for i,x in enumerate(inc):
            j=where.get((x['task'],pm[x['task']][x['pair']],x['cls']))
            if j is None:j=int(rng.choice(strat[(x['task'],x['cls'])]))
            perm.append(j)
        null.append(pc(rp,rc[perm]))
    null=np.nan_to_num(np.array(null));p=float((np.sum(null>=obs)+1)/(NP+1));p95=float(np.percentile(null,95))
    lay=np.array([x['layer'] for x in inc]);rpd=rp.copy();rcd=rc.copy()
    for L_ in np.unique(lay):mk=lay==L_;rpd[mk]-=rp[mk].mean();rcd[mk]-=rc[mk].mean()
    obs_l=pc(rpd,rcd);play={};ptask={}
    for x in inc:play[x['pair']]=x['layer'];ptask[x['pair']]=x['task']
    cand={u:[v for v in play if v!=u and ptask[v]==ptask[u] and abs(play[v]-play[u])<=1] for u in play};nl=[]
    for _ in range(NP):
        pm={u:(cand[u][int(rng.integers(len(cand[u])))] if cand[u] else u) for u in play};perm=[]
        for i,x in enumerate(inc):
            j=where.get((x['task'],pm[x['pair']],x['cls']))
            if j is None:
                pool=[k for k in strat[(x['task'],x['cls'])] if abs(inc[k]['layer']-x['layer'])<=1] or strat[(x['task'],x['cls'])];j=int(rng.choice(pool))
            perm.append(j)
        nl.append(pc(rpd,rcd[perm]))
    nl=np.nan_to_num(np.array(nl));p_l=float((np.sum(nl>=obs_l)+1)/(NP+1));p95_l=float(np.percentile(nl,95))
    units=sorted({x['neuron'] for x in inc});ix={u:[i for i,x in enumerate(inc) if x['neuron']==u] for u in units};bc=[]
    for _ in range(2000):
        ii=np.concatenate([ix[u] for u in rng.choice(units,len(units))])
        if len(set(ii))>2 and np.std(rp[ii])>0 and np.std(rc[ii])>0:bc.append(pc(rp[ii],rc[ii]))
    ci=[float(np.percentile(bc,2.5)),float(np.percentile(bc,97.5))] if bc else None
    return dict(n=len(inc),n_pairs=len(play),n_neurons=len(units),n_tasks=len(tp),pearson=obs,spearman=obs_s,pearson_ci95_neuron_bootstrap=ci,
        null_p95=p95,p=p,within_task_pass=bool(p<0.05 and obs>p95),
        layer=dict(pearson_demeaned=obs_l,null_p95=p95_l,p=p_l,passes=bool(p_l<0.05 and obs_l>p95_l),n_layers=int(len(np.unique(lay)))))
# ------------------------------------------------------------------ Q2: która kopia przejmuje (recenzja B2/H6, Runda 2 R2-B1.7, R2-M1)
U_X=10;Q2_MIN_CELLS=12;Q2_MIN_NEURONS=8;Q2_GATE_CELLS=8;Q2_GATE_NEURONS=5;Q2_MIN_RULES_DIFFER=5;U_ABS=0.05;Q2_MIN_BASELINE=8
def u_share(c):
    """miara wtórna (prereg): u = |e_głębsza| / (|e_płytsza| + |e_głębsza|), gdy max|e| >= max(0,05; 10*ctrl_max); inaczej None."""
    js=sorted(int(j) for j in c['copies']);sh,dp=c['copies'][js[0]],c['copies'][js[-1]]
    thr=max(U_ABS,U_X*max(sh.get('ctrl_max',0),dp.get('ctrl_max',0)))
    if max(abs(sh['effect']),abs(dp['effect']))<thr:return None
    return abs(dp['effect'])/(abs(sh['effect'])+abs(dp['effect']))
def u_raw(c):
    """miara CIĄGŁA bez progu (linia bazowa położenia, R2-B1.7): u_raw = |e_g| / (|e_p| + |e_g|); None tylko przy 0/0."""
    js=sorted(int(j) for j in c['copies']);a,b=abs(c['copies'][js[0]]['effect']),abs(c['copies'][js[-1]]['effect'])
    return None if a+b==0 else b/(a+b)
def _med_ci(tr,B=2000,seed=1118):
    if len(tr)<3:return None
    by={};[by.setdefault((l,n),[]).append(u) for l,n,u in tr];ks=list(by);rng=np.random.default_rng(seed)
    bs=[np.median(np.concatenate([by[ks[i]] for i in rng.integers(len(ks),size=len(ks))])) for _ in range(B)]
    return [float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
def q2_summary(cells,baseline=None):
    """cells: [dict(l,n,task, deepest, max_cos, rules_differ, cos={j:cos}, copies={j:dict(confirmed,effect,ctrl_max)})] (>=2 silne kopie).
    WIĄŻE wyłącznie wynik przesiewu środkowego (heavy_F_screen child); q2 w heavy_F_test = opis.
    Przejmuje = jedyna kopia spełniająca confirmed(); obie -> większy |efekt| (osobno). JEDNOSTKA = neuron rodzica (także dla reguł,
    R2-M1): komórki neuronu w kilku zadaniach -> głos większości (remis pominięty), rozrzut raportowany.
    Odczyt: POPARTA, gdy dolna granica CI udziału najgłębszej > 0,5 ORAZ przewyższa linię bazową położenia; OBALONA, gdy górna < 0,7;
    inaczej INCONCLUSIVE; UNDERPOWERED < 12 komórek z jedną aktywną kopią lub < 8 neuronów.
    LINIA BAZOWA POŁOŻENIA (R2-B1.7): neurony bez rodowodu z komórką (niepotwierdzeni kandydaci przesiewu rodzica z tej samej warstwy
    i zadania; uzupełnienie: dopasowani normą) ablowani w OBU kopiach dziecka; miara CIĄGŁA bez progu u_raw (nie bywa pusta).
    Przewyższa = Mann–Whitney jednostronny u_raw(komórki) > u_raw(linia) p < 0,05 (+ opis: odsetek u_raw > 0,5 w obu).
    < 8 wartości bazowych -> POPARTA_NO_BASELINE (nie POPARTA); p >= 0,05 -> POPARTA_LAYER (przewaga głębszej = położenie).
    Predyktor w obrębie warstwy: Spearman(Δcos − średnia warstwy rodzica, u_raw)."""
    from scipy.stats import spearmanr,mannwhitneyu,binomtest
    both=neither=only_deep=only_shallow=0;rows=[];per_neuron={};rd_n={};us=[];ur=[];dcos=[];lay=[]
    for c in cells:
        js=sorted(int(j) for j in c['copies']);deep=max(js);act=[j for j in js if c['copies'][j]['confirmed']]
        if not act:neither+=1;winner=None
        elif len(act)==1:
            winner=act[0]
            if winner==deep:only_deep+=1
            else:only_shallow+=1
        else:both+=1;winner=max(act,key=lambda j:abs(c['copies'][j]['effect']))
        u=u_share(c);uw=u_raw(c)
        if u is not None:us.append(u)
        if uw is not None:
            ur.append(uw)
            if c.get('cos'):cs={int(k):v for k,v in c['cos'].items()};dcos.append((cs[deep]-cs[min(js)],uw,c['l']))
        if len(act)==1:
            per_neuron.setdefault((c['l'],c['n']),[]).append(winner==deep)
            if c.get('rules_differ'):rd_n.setdefault((c['l'],c['n']),[]).append((winner==c['deepest'],winner==c['max_cos']))
        rows.append(dict(l=c['l'],n=c['n'],task=c['task'],active=act,winner=winner,deepest=deep,max_cos=c.get('max_cos'),rules_differ=c.get('rules_differ'),u=u,u_raw=uw))
    n_single=only_deep+only_shallow;votes=[sum(v)*2>len(v) for v in per_neuron.values() if sum(v)*2!=len(v)]
    k=int(sum(votes));n1=len(votes);ci=FC.clopper_pearson(k,n1)
    rv=[]
    for v in rd_n.values():
        d=sum(x[0] for x in v);m=sum(x[1] for x in v)
        if d*2!=len(v):rv.append(d*2>len(v))
    rd=dict(n_neurons=len(rv),deepest_hits=int(sum(rv)),maxcos_hits=int(len(rv)-sum(rv)),descriptive_only=len(rv)<Q2_MIN_RULES_DIFFER,
            binom_p=float(binomtest(int(sum(rv)),len(rv)).pvalue) if rv else None)
    bu=[x for x in (baseline or []) if x is not None];base=dict(n_baseline=len(bu))
    if ur and bu:
        p=float(mannwhitneyu(ur,bu,alternative='greater').pvalue)
        base.update(median_u_raw_cells=float(np.median(ur)),median_u_raw_baseline=float(np.median(bu)),share_deeper_cells=float(np.mean(np.array(ur)>0.5)),
                    share_deeper_baseline=float(np.mean(np.array(bu)>0.5)),p_cells_gt_baseline=p)
    if n_single<Q2_MIN_CELLS or len(per_neuron)<Q2_MIN_NEURONS:v='UNDERPOWERED'
    elif ci[0]>0.5:
        if len(bu)<Q2_MIN_BASELINE:v='POPARTA_NO_BASELINE'
        elif base.get('p_cells_gt_baseline',1)>=0.05:v='POPARTA_LAYER'
        else:v='POPARTA'
    elif ci[1]<0.7:v='OBALONA'
    else:v='INCONCLUSIVE'
    sp=None
    if len(dcos)>=5:
        x=np.array([a for a,_,_ in dcos]);y=np.array([b for _,b,_ in dcos]);L_=np.array([c for _,_,c in dcos])
        for l in set(L_):m=L_==l;x[m]-=x[m].mean()
        if np.std(x)>0 and np.std(y)>0:r=spearmanr(x,y);sp=dict(rho=float(r.statistic),p=float(r.pvalue),n=len(y))
    return dict(n_cells=len(cells),both_active=both,neither=neither,only_deepest=only_deep,only_shallower=only_shallow,single_active_cells=n_single,
        neurons_single=n1,neurons_deepest=k,deepest_share_neurons=k/n1 if n1 else None,ci95=ci,rules_differ=rd,
        u=dict(n=len(us),median=float(np.median(us)) if us else None,ci95_neuron_bootstrap=_med_ci([(r['l'],r['n'],r['u']) for r in rows if r['u'] is not None])),
        u_raw=dict(n=len(ur),median=float(np.median(ur)) if ur else None,ci95_neuron_bootstrap=_med_ci([(r['l'],r['n'],r['u_raw']) for r in rows if r['u_raw'] is not None])),
        u_note='R3-M1: przy UNDERPOWERED z powodu „obie aktywne” mediana u (CI bootstrap po neuronach) = wynik OPISOWY',
        spearman_dcos_within_layer=sp,position_baseline=base,verdict=v,binding='TAK (heavy_F_screen child)',cells=rows)
# ------------------------------------------------------------------ zamrożenie dwustopniowe (recenzja M6)
def require_freeze(pair,stage):
    """stage 1: FROZEN1_<para>.json (przed biegami rodzica); stage 2: FROZEN2_<para>.json (przed pierwszym forwardem dziecka).
    Sprawdza wewnętrzne sha i sha kodu z chwili zamrożenia. Pomijane w SMOKE / syntetycznie."""
    smoke_guard()
    if os.environ.get('F_SYNTH_ROWS') and not os.environ.get('F_SELFTEST_FREEZE'):return None
    f=FC.FAM/f'FROZEN{stage}_{pair}.json'
    if not f.exists():raise SystemExit(f'REFUSE: brak {f.name} (python -m atlas.heavy_F_freeze {pair} {stage})')
    d=load(f);s=d.pop('sha256',None)
    if FC.sha_obj(d)!=s:raise SystemExit(f'REFUSE: {f.name} zmieniony po zamrożeniu')
    for k,h in d.get('code',{}).items():
        if FC.sha_file(FC.ROOT/'atlas'/k)!=h:raise SystemExit(f'REFUSE: atlas/{k} zmieniony od {f.name}')
    d['sha256']=s;return d
# ------------------------------------------------------------------ bramka jakości bazowej na FIT, dla KAŻDEGO modelu (R2-B1.4)
def fit_quality(S,fit,CK=None):
    """jedno przejście bazowe (bez wariantów) po wierszach FIT danego modelu -> base_quality per zadanie."""
    R=stream(S,fit,[],CK=CK,sig=dict(st='fitq',n=len(fit)));m=np.full(len(fit),np.nan)
    for (t,lab),v in R['m'].items():
        if lab=='base':k=~np.isnan(v);m[k]=v[k]
    return base_quality(fit,m)
# ------------------------------------------------------------------ rangi przesiewu przodków (Q3, R2-B1.8 / M5)
def atlas_scores(S,fit,contrast):
    """odtwarza statystyki przejścia 1 stream_atlas (DLA bez dzielenia przez rms, CON = |śrA−śrB|/sd·||w_down||) dla WSZYSTKICH
    neuronów i warstw rodzica (FIT), bez wariantów; zwraca {task: dict(dla=(L,ff) float32, con=(L,ff)|None)}. Tylko forwardy rodzica."""
    tg={};ff=S.cfg.intermediate_size
    for i,r in enumerate(fit):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    H={g:S.emb(torch.tensor([fit[i]['ids'] for i in idx])) for g,idx in tg.items()};g_=S.norm.weight.detach()
    tasks=sorted({r['task'] for r in fit});DLA={t:np.zeros((S.L,ff),np.float32) for t in tasks};CON={t:np.zeros((S.L,ff),np.float32) for t in tasks}
    with torch.inference_mode():
        for l in range(S.L):
            ram_layer(lambda:None);S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l;Wd=S.layer.mlp.down_proj.weight;wn=Wd.norm(dim=0)
            acts={}
            for g,idx in tg.items():
                S.mode='capture';H[g]=S.step(H[g]);S.mode=None;acts[g]=S.cap
            for t in tasks:
                ii=[(g,k) for g,idx in tg.items() if g[0]==t for k in range(len(idx))];A=torch.cat([acts[g] for g in tg if g[0]==t]).double()
                rid=[i for g,idx in tg.items() if g[0]==t for i in idx]
                U=torch.stack([(S.head[fit[i]['pos_id']]-S.head[fit[i]['neg_id']])*g_ for i in rid]).double()
                DLA[t][l]=((A*(U@Wd.double())).sum(0)/len(rid)).float().numpy()
                pair=contrast.get(t)
                if pair:
                    ca=[k for k,i in enumerate(rid) if fit[i]['cls']==pair[0]];cb=[k for k,i in enumerate(rid) if fit[i]['cls']==pair[1]]
                    if ca and cb:CON[t][l]=((A[ca].mean(0)-A[cb].mean(0)).abs()/torch.sqrt(torch.clamp(A.pow(2).mean(0)-A.mean(0)**2,min=0)+1e-6)*wn.double()).float().numpy()
    return {t:dict(dla=DLA[t],con=CON[t] if contrast.get(t) else None) for t in tasks}
def rank_of(scores,t,l,n):
    """ranga (0 = najlepszy) neuronu w przesiewie przodka: min po DLA (|.|) i CON — jak stream_atlas (top-K z każdego źródła)."""
    sc=scores.get(t)
    if sc is None:return None
    d=np.abs(sc['dla']).ravel();r=dict(dla=int((d>d[l*sc['dla'].shape[1]+n]).sum()))
    if sc.get('con') is not None:c=sc['con'].ravel();r['con']=int((c>c[l*sc['con'].shape[1]+n]).sum())
    r['min']=min(r.values());return r

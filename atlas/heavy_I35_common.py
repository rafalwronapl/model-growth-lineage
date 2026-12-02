"""TEST I35 (SZKIC 2026-11-16): dziedziczenie znaku efektu przy pogłębieniu Qwen3.5-9B -> Qwen3.5-27B.
Specyfikacja: docs/PREREG_I35_qwen35_2026-11-16_SZKIC.md (NIEZAMROŻONA; ten kod wymaga niezależnej recenzji przed biegiem pełnym).
Wspólne, deterministyczne definicje dla atlas/heavy_I35_lineage.py, heavy_I35_predict.py, heavy_I35_test.py.

- PARA (env I35_PAIR, zamrażana w predykcji): 'post' = Qwen3.5-9B -> Qwen3.5-27B (pierwszorzędna, §1), 'base' = Qwen3.5-9B-Base -> 27B.
- MAPA głębokości (copy_fate, §0): '0-7:0;8-23:0,16,32;24-31:32' (8 + 3x16 + 8 = 64). Ten sam indeks neuronu ('old').
  Mapa dla pary 'post' wymaga potwierdzenia z wag (heavy_I35_lineage -> lineage_post.json, verdict MAP_CONFIRMED), krok S0.
- Bliźniak szerokości: n+12288 dla n<5120 (H4, wtórne).
- Slot H1 = kopia o max cos(down) rodzic<->kopia (wyłącznie z wag, select_slot).
- Zadania held-out: plans/I35_tasks_2026-11-16.json (near/far/contrast).
- Wiersze: identyczne jak stream_atlas.main (build(version=3), select_rows(hash, battery 3), rng 11), CONTRAST = zadania held-out.
- Ekspozycja (S1): blokująco tylko artefakty 9B/9B-Base/27B + listy zadań użytych w I/I3/atlasie; inne Qwen3.5 opisowo.
- RAM: free_gb/swap_gb, wait_ram (TYLKO w orkiestratorze, który nie trzyma modelu), run_stage (każdy ciężki etap w podprocesie;
  kod 75 = pauza z zapisanym checkpointem -> wait_ram -> wznowienie; nigdy kill), ram_guard dla run_variants.
- Smoke: SMOKE=1 [TODO_SMOKE=8] [I35_SMOKE_TASKS=2] -> katalog I35_smoke; I35_SMALL=1 -> syntetyczne małe modele
  (make_smoke_models: rodzic 8 warstw -> dziecko 16 warstw, mapa '0-1:0;2-5:0,4,8;6-7:8', bliźniak n+48 dla n<16), liczby bez znaczenia.
- Selftest (bez modeli): python -m atlas.heavy_I35_common --selftest ; modele smoke: --make-smoke-models ; S3: --s3 <model> [n_layers]
"""
import os,re,sys,json,glob,time,hashlib,subprocess
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
SMOKE=int(os.environ.get('SMOKE','0') or 0)
SMALL=os.environ.get('I35_SMALL','')=='1'
assert not SMALL or SMOKE,'I35_SMALL=1 wymaga SMOKE=1'
PAIR=os.environ.get('I35_PAIR','post')
assert PAIR in ('post','base'),PAIR
BASE=ROOT/'analysis'/'atlas'/'heavy_1116'
def outdir(step):
    d=BASE/(step+('_smoke' if SMOKE else ''));d.mkdir(parents=True,exist_ok=True);return d
O=outdir('I35')
PRED_F=O/'prediction.json'
FULL_PRED_F=BASE/'I35'/'prediction.json'
CHILD_FWD_LOG=BASE/'I35_child_forward_log.jsonl'   # każdy prawdziwy forward 27B dopisuje tu wpis PRZED startem (S5)
TASKS_F=ROOT/'plans'/'I35_tasks_2026-11-16.json'
MODELS_EXT=Path(os.environ.get('I35_MODELS_DIR','D:/interpretability-lab-models'))
# ------------------------------------------------------------------ modele / mapa
if SMALL:
    PARENT,CHILD='_I35smoke_parent','_I35smoke_child'
    MAP_SPEC='0-1:0;2-5:0,4,8;6-7:8';FF_PARENT,FF_CHILD=48,64;NL_PARENT,NL_CHILD=8,16
else:
    PARENT={'post':'Qwen3.5-9B','base':'Qwen3.5-9B-Base'}[PAIR];CHILD='Qwen3.5-27B'
    MAP_SPEC='0-7:0;8-23:0,16,32;24-31:32';FF_PARENT,FF_CHILD=12288,17408;NL_PARENT,NL_CHILD=32,64
REF_LINEAGE=ROOT/'analysis'/'atlas'/'lineage'/'Qwen_Qwen3.5-9B-Base__Qwen_Qwen3.5-27B.json'   # zmierzona (zdalnie) para 9B-Base -> 27B
def parse_spec(spec):
    dm={}
    for part in spec.split(';'):
        rg,offs=part.split(':');a,b=map(int,rg.split('-'))
        for l in range(a,b+1):dm[l]=[l+int(o) for o in offs.split(',')]
    return dm
DEPTH_MAP=parse_spec(MAP_SPEC)
def child_layers(l):return list(DEPTH_MAP[l])
def slot_offsets(l):return [c-l for c in DEPTH_MAP[l]]
def twin(n):return n+FF_PARENT if n<FF_CHILD-FF_PARENT else None
def select_slot(cos_down):
    """cos_down: {child_layer: cos(down) rodzic<->kopia}. H1 = max cos; remis -> najgłębsza (deterministycznie)."""
    return max(cos_down,key=lambda c:(cos_down[c],c))
def model_dir(name):
    """katalog modelu: models/<name> (junction) albo I35_MODELS_DIR/<name>."""
    p=ROOT/'models'/name
    return p if p.exists() else MODELS_EXT/name
def require_models_link(name):
    """stream_atlas.main czyta ROOT/models/<name>; bez junction odmowa z instrukcją (nie tworzymy linków sami)."""
    p=ROOT/'models'/name
    if not p.exists():raise SystemExit(f'REFUSE: brak {p}. Utwórz junction: mklink /J "{p}" "{MODELS_EXT/name}"')
    if not list(p.glob('*.safetensors')):raise SystemExit(f'REFUSE: {p} nie ma plików safetensors (pobieranie niezakończone?)')
    return p
# ------------------------------------------------------------------ zadania
TJ=json.load(open(TASKS_F,encoding='utf-8'))
HELDOUT_NEAR=list(TJ['near']);HELDOUT_FAR=list(TJ['far'])
HELD_CONTRAST={t:(tuple(v) if v else None) for t,v in TJ['contrast'].items()}
if SMOKE and os.environ.get('I35_SMOKE_TASKS'):
    k=int(os.environ['I35_SMOKE_TASKS']);sel=(HELDOUT_NEAR[:1]+HELDOUT_FAR[:1]+HELDOUT_NEAR[1:]+HELDOUT_FAR[1:])[:k]
    HELDOUT_NEAR=[t for t in HELDOUT_NEAR if t in sel];HELDOUT_FAR=[t for t in HELDOUT_FAR if t in sel]
HELDOUT=HELDOUT_FAR+HELDOUT_NEAR
HELD_CONTRAST={t:HELD_CONTRAST[t] for t in HELDOUT}
USED_BEFORE=sorted({t for v in TJ['excluded_already_used'].values() for t in v})
PER_TASK=(int(os.environ.get('TODO_SMOKE','0') or 0) or 8) if SMOKE else 48
K=4;N_CTRL_ATLAS=5
N_RAND=10;N_MATCH=4;N_HC=2;HC_POOL=12;HC_COS_TOL=0.05;HC_EFF_MAX=0.05
ABS_THR=0.10;ATLAS_ABS=0.25;ATLAS_X=10
MINB=2 if SMALL else 5
BOOT_B=2000
MIN_CELLS=6;MIN_TASKS=4
# ------------------------------------------------------------------ hashe
def sha_obj(o):return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
CODE_FILES=('heavy_I35_common.py','heavy_I35_predict.py','heavy_I35_test.py','heavy_I35_lineage.py','stream_qwen35.py','stream_atlas.py','tasks.py','stream_redundancy.py','todo_common.py')
def code_hashes():return {f:sha_file(ROOT/'atlas'/f) for f in CODE_FILES}
def save(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp')
    with open(tmp,'w',encoding='utf-8') as f:json.dump(obj,f,indent=1,ensure_ascii=False)
    os.replace(tmp,path)
def load(path,default=None):
    try:
        with open(path,encoding='utf-8') as f:return json.load(f)
    except Exception:return default
def log(*a):print(time.strftime('%m-%d %H:%M:%S'),*a,flush=True)
def lowprio(threads=2,idle=False):
    import torch;torch.set_num_threads(threads);os.environ['ATLAS_THREADS']=str(threads)
    try:
        import psutil;psutil.Process().nice((psutil.IDLE_PRIORITY_CLASS if idle else psutil.BELOW_NORMAL_PRIORITY_CLASS) if os.name=='nt' else (19 if idle else 10))
    except Exception as e:print('nice failed',e,flush=True)
# ------------------------------------------------------------------ RAM: pauza, nie kill; etapy w podprocesach
def free_gb():
    import psutil;return psutil.virtual_memory().available/2**30
def swap_gb():
    import psutil;return psutil.swap_memory().used/2**30
EX_PAUSE=75
STOP_F=O/'STOP'                     # M-2: plik STOP = przerwij oczekiwanie / orkiestrację (decyzja C)
WAIT_MAX_H=float(os.environ.get('I35_WAIT_MAX_H','12'))
def wait_ram(need_gb,tag,swap_base=None,swap_max=2.0,poll=60,said_every=1800,max_h=None):
    """Czeka (sleep), aż wolny RAM >= need_gb i przyrost swapu wobec swap_base <= swap_max. Wolno wołać TYLKO z procesu,
    który nie trzyma modelu (orkiestrator) -- inaczej znane zakleszczenie (proces czeka na pamięć, którą sam zajmuje)."""
    said=0;t0=time.time();max_h=WAIT_MAX_H if max_h is None else max_h
    while True:
        if STOP_F.exists():raise SystemExit(f'STOP: plik {STOP_F} -- przerwane na żądanie (stan zapisany w checkpointach)')
        f=free_gb();sw=swap_gb()-(swap_base if swap_base is not None else swap_gb())
        if f>=need_gb and sw<=swap_max:break
        if time.time()-t0>max_h*3600:
            STOP_F.write_text(f'{time.strftime("%Y-%m-%d %H:%M:%S")} wait_ram {tag}: {max_h} h bez pamięci (free={f:.1f} need={need_gb} swap+={sw:.1f}); decyzja C, usuń plik, by wznowić\n',encoding='utf-8')
            raise SystemExit(f'STOP: {max_h} h oczekiwania na RAM ({tag}); zapisano {STOP_F}')
        if time.time()-said>said_every:log(f'WAIT RAM {tag}: free={f:.1f} GB need={need_gb} swap+={sw:.1f} GB');said=time.time()
        time.sleep(poll)
    log(f'RAM ok {tag}: free={free_gb():.1f} GB need={need_gb}')
def ram_guard(min_free_gb,swap_base,swap_max=2.0):
    """dla run_variants(guard=...): True -> checkpoint + Pause -> podproces kończy się kodem 75 (pamięć zwolniona)."""
    def g(l):
        f=free_gb();sw=swap_gb()-swap_base
        if f<min_free_gb or sw>swap_max:log(f'RAM GUARD po warstwie {l}: free={f:.1f} GB swap+={sw:.1f} GB -> pauza (checkpoint zapisany)');return True
        return False
    return g
def run_stage(module,stage,need_gb,extra_env=None,max_restarts=200):
    """Uruchamia `python -m module --stage stage` w podprocesie; przed każdym (re)startem wait_ram w TYM procesie (bez modelu).
    Kod 75 = pauza RAM z checkpointem -> czekaj i wznów; 0 = gotowe; inny = błąd."""
    swap_base=swap_gb();env=dict(os.environ,**(extra_env or {}),I35_SWAP_BASE=f'{swap_base:.3f}')
    for k in range(max_restarts):
        wait_ram(need_gb,f'{module}:{stage}',swap_base)
        log(f'stage {stage}: start (próba {k+1})');rc=subprocess.call([sys.executable,'-m',module,'--stage',stage],cwd=str(ROOT),env=env)
        if rc==0:log(f'stage {stage}: OK');return
        if rc==EX_PAUSE:
            log(f'stage {stage}: pauza RAM (kod 75), czekam na pamięć');time.sleep(30)
            # M-2: pagefile Windows rzadko maleje -> gdy wolny RAM wrócił, baza swapu przeliczana (bez livelocku)
            if free_gb()>=need_gb:swap_base=swap_gb();env['I35_SWAP_BASE']=f'{swap_base:.3f}';log(f'stage {stage}: nowa baza swapu {swap_base:.1f} GB')
            continue
        raise SystemExit(f'stage {stage} failed rc={rc}')
    raise SystemExit(f'stage {stage}: za dużo pauz')
def stage_swap_base():return float(os.environ.get('I35_SWAP_BASE',swap_gb()))
# ------------------------------------------------------------------ S5: żadnego forwardu 27B przed predykcją
def log_child_forward(what):
    """wołane przez każdy etap, który uruchomi PRAWDZIWY forward 27B (nie w SMALL), PRZED forwardem."""
    if SMALL:return
    BASE.mkdir(parents=True,exist_ok=True)
    with open(CHILD_FWD_LOG,'a',encoding='utf-8') as f:f.write(json.dumps(dict(t=time.strftime('%Y-%m-%d %H:%M:%S'),what=what,smoke=SMOKE,pair=PAIR))+'\n')
def child_forward_evidence():
    """lista dowodów forwardu 27B (pusta = brak). Pliki wagowe (lineage/copy_fate/copy_roles/triangle/remote) nie są forwardem."""
    if SMALL:
        ev=[str(p) for p in (O/'test_ckpt.json',O/'result.json',O/'test_ablation.partial.pt') if p.exists()];return ev
    ev=[]
    if CHILD_FWD_LOG.exists():ev.append(str(CHILD_FWD_LOG))
    for d in (BASE/'I35',BASE/'I35_smoke'):
        for nm in ('test_ckpt.json','result.json','test_ablation.partial.pt',f'{CHILD}_atlasI35.json',f'{CHILD}_atlasI35.partial.pt'):
            if (d/nm).exists():ev.append(str(d/nm))
    for p in glob.glob(str(ROOT/'analysis'/'atlas'/'stream_atlas'/f'{CHILD}*'))+glob.glob(str(ROOT/'analysis'/'atlas'/'**'/f'*{CHILD}*atlas*'),recursive=True):
        ev.append(p)
    return sorted(set(ev))
# ------------------------------------------------------------------ S0: mapa
def check_map(lin,spec=None,ref=None,min_ratio=0.5,null_x=3.0):
    """lin: wynik lineage (dict z 'layers': [{la,best_lb,offset,best_diag,null_at_best}] oraz opcjonalnie 'slots':
    [{la,cl,cos_gate,null_gate}]). Warunki: (a) dla każdej warstwy la>0 najlepszy offset należy do offsetów mapy, diag > null_x*null;
    (b) jeśli są 'slots': każdy slot mapy ma cos_gate > null_x*null_gate (kopia istnieje pod tym samym indeksem);
    (c) ref (para 9B-Base): diag >= min_ratio * diag ref dla wspólnych la. L0 pominięta (§0: bez dopasowania także w 9B-Base)."""
    dm=parse_spec(spec or MAP_SPEC);bad=[];rows=[]
    rd={r['la']:r['best_diag'] for r in (ref or {}).get('layers',[])}
    for r in lin.get('layers',[]):
        la=r['la']
        if la==0 or la not in dm:continue
        offs=[c-la for c in dm[la]];ok_off=r['offset'] in offs;ok_null=r['best_diag']>null_x*max(r['null_at_best'],1e-6)
        ok_ref=True if la not in rd else r['best_diag']>=min_ratio*rd[la]
        rows.append(dict(la=la,offset=r['offset'],allowed=offs,diag=r['best_diag'],null=r['null_at_best'],ref_diag=rd.get(la),ok=bool(ok_off and ok_null and ok_ref)))
        if not rows[-1]['ok']:bad.append(la)
    srows=[]
    for s in lin.get('slots',[]):
        ok=s['cos_gate']>null_x*max(abs(s['null_gate']),1e-3)
        srows.append(dict(s,ok=bool(ok)))
        if not ok:bad.append(f"slot L{s['la']}->L{s['cl']}")
    if lin.get('slots'):
        need={(la,c) for la,cs in dm.items() if la>0 for c in cs};have={(s['la'],s['cl']) for s in lin['slots']}
        miss=sorted(need-have)
        if miss and lin.get('slots_complete',True):bad.append(f'brak slotów {miss[:5]}...')
    v='MAP_CONFIRMED' if rows and not bad else 'MAP_NOT_CONFIRMED'
    return dict(verdict=v,bad=bad,layers=rows,slots=srows,spec=spec or MAP_SPEC)
def check_layer_types(tp,tc,spec=None):
    """typ warstwy (linear/full attention) rodzica i każdej kopii musi być zgodny (offsety 16/32 to wielokrotności 4)."""
    dm=parse_spec(spec or MAP_SPEC);bad=[(l,c,tp[l],tc[c]) for l,cs in dm.items() for c in cs if tp[l]!=tc[c]]
    return dict(ok=not bad,bad=bad)
def map_status():
    """S0 dla bieżącej pary: post -> lineage_post.json (lokalne wagi) MUSI mieć MAP_CONFIRMED; base -> lineage_base.json
    albo zdalnie zmierzony REF_LINEAGE (check_map)."""
    f=O/f'lineage_{PAIR}.json' if not SMALL else O/'lineage_small.json'
    L=load(f)
    if L:return dict(source=os.path.relpath(f,ROOT),sha256=sha_file(f),**L['map'])
    if PAIR=='base' and not SMALL and REF_LINEAGE.exists():
        return dict(source=os.path.relpath(REF_LINEAGE,ROOT),sha256=sha_file(REF_LINEAGE),**check_map(load(REF_LINEAGE)))
    return dict(source=None,verdict='MAP_MISSING',bad=['brak pliku lineage dla pary '+PAIR])
# ------------------------------------------------------------------ S1: ekspozycja
def _mentions(txt,t):return bool(re.search(r'["\']'+re.escape(t)+r'(["\']|\|)',txt))
def exposure_files():
    A=ROOT/'analysis'/'atlas';strict=[];other=[]
    names=('Qwen3.5-9B','Qwen3.5-27B','Qwen_Qwen3.5-9B','Qwen_Qwen3.5-27B','Qwen__Qwen3.5-9B','Qwen__Qwen3.5-27B','copy_roles_q35','triangle_q35','sae_q35')
    for f in glob.glob(str(A/'**'/'*'),recursive=True):
        p=f.replace('\\','/')
        if not os.path.isfile(f) or not p.endswith(('.json','.md','.txt','.jsonl')) or os.path.getsize(f)>200e6:continue
        if '/heavy_1116/I35' in p:continue
        if any(n in p for n in names):strict.append(f)
        elif 'Qwen3.5' in p or 'qwen35' in p.lower() or 'Qwen3_5' in p:other.append(f)
    return sorted(set(strict)),sorted(set(other))
def exposure_report(strict=True):
    rep=dict(files=[],hits={},family_other_hits={},used_before_overlap=sorted(set(HELDOUT)&set(USED_BEFORE)))
    S,Oth=exposure_files()
    for f in S:
        try:txt=open(f,encoding='utf-8',errors='ignore').read()
        except Exception:continue
        rep['files'].append(os.path.relpath(f,ROOT))
        for t in HELDOUT:
            if _mentions(txt,t):rep['hits'].setdefault(t,[]).append(os.path.relpath(f,ROOT))
    for f in Oth:
        try:txt=open(f,encoding='utf-8',errors='ignore').read()
        except Exception:continue
        for t in HELDOUT:
            if _mentions(txt,t):rep['family_other_hits'].setdefault(t,[]).append(os.path.relpath(f,ROOT))
    rep['n_files']=len(rep['files']);rep['n_family_other']=len(Oth)
    # kontrola pozytywna detektora: zadania atlasu rdzenia muszą być wykryte w atlasie Qwen3-14B (I3)
    pc={};pf=glob.glob(str(ROOT/'analysis'/'atlas'/'stream_atlas'/'Qwen3-14B*.json'))+glob.glob(str(ROOT/'analysis'/'atlas'/'heavy_1110'/'I_qwen3'/'Qwen3-14B_atlasI.json'))
    for f in pf:
        txt=open(f,encoding='utf-8',errors='ignore').read()
        for t in ('pronoun_so','sva_was','tense'):
            if _mentions(txt,t):pc[t]=pc.get(t,0)+1
    rep['positive_control']=pc;rep['positive_control_files']=[os.path.relpath(f,ROOT) for f in pf]
    if strict and not SMALL:
        assert not rep['used_before_overlap'],('zadanie held-out było już użyte',rep['used_before_overlap'])
        assert pc,'detektor ekspozycji nie przeszedł kontroli pozytywnej (brak atlasu Qwen3-14B?)'
        assert not rep['hits'],('zadanie held-out obecne w artefakcie 9B/27B',rep['hits'])
    return rep
# ------------------------------------------------------------------ wiersze (jak stream_atlas.main)
def rows(sh):
    from atlas import stream_atlas as SA
    from atlas.tasks import build
    SA.CONTRAST=dict(HELD_CONTRAST)
    rr=[r for r in build(sh,max_per_task=PER_TASK*2,tasks=HELDOUT,version=3)]
    for r in rr:r['ids']=sh.ids([r['text']])[0]
    rng=np.random.default_rng(11)
    return SA.select_rows(rr,PER_TASK,rng,'hash',3)
def rows_digest(fit,test):
    return {t:dict(fit=sha_obj([r['text'] for r in fit if r['task']==t]),test=sha_obj([r['text'] for r in test if r['task']==t]),
                   ids=sha_obj([r['ids'] for r in test if r['task']==t]),n_fit=sum(r['task']==t for r in fit),n_test=sum(r['task']==t for r in test)) for t in HELDOUT}
def tokenizer_shim(name):
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    return Shim(AutoTokenizer.from_pretrained(model_dir(name)))
def cell_key(task,eval_cls):return f'{task}|{eval_cls if eval_cls is not None else "ALL"}'
def cell_rows(test,task,eval_cls):return [i for i,r in enumerate(test) if r['task']==task and (eval_cls is None or r['cls']==eval_cls)]
def n_blocks(test,task,eval_cls):return len({test[i]['block'] for i in cell_rows(test,task,eval_cls)})
# ------------------------------------------------------------------ statystyka (wspólna dla predict/test)
def holm(ps,alpha=0.05):
    ps=np.asarray(ps,float);m=len(ps);o=np.argsort(ps);ok=np.zeros(m,bool)
    for k,i in enumerate(o):
        if ps[i]<=alpha/(m-k):ok[i]=True
        else:break
    return ok
def boot_p(dp,dc,blocks,sign,B=2000,seed=0):
    """jednostronne p dla sign*(mean dp - średnia kontroli) <= 0, losowanie bloków leksykalnych (jak heavy_I3_test.boot_p)."""
    ub=sorted(set(blocks));ix={b:np.where(np.array(blocks)==b)[0] for b in ub};rng=np.random.default_rng(seed);le=0
    dc=np.asarray(dc).reshape(len(dc),-1) if len(dc) else np.zeros((0,len(dp)))
    for _ in range(B):
        sel=np.concatenate([ix[b] for b in rng.choice(ub,len(ub),replace=True)])
        le+=sign*(dp[sel].mean()-(dc[:,sel].mean() if len(dc) else 0.0))<=0
    return (1+le)/(B+1)
def fisher_greater(a,na,b,nb):
    import math
    if not na or not nb:return 1.0
    K=a+b;N=na+nb;den=math.comb(N,na)
    return float(sum(math.comb(K,x)*math.comb(N-K,na-x) for x in range(a,min(K,na)+1))/den)
def cochran_armitage(hits,ns,scores=None):
    """jednostronny test trendu rosnącego (H2: trafność rośnie z tercylem cos). Zwraca (z, p)."""
    from math import erf,sqrt
    k=len(ns);sc=np.arange(k,dtype=float) if scores is None else np.asarray(scores,float)
    h=np.asarray(hits,float);n=np.asarray(ns,float);N=n.sum()
    if N==0:return 0.0,1.0
    pb=h.sum()/N
    if pb in (0.0,1.0):return 0.0,1.0
    T=(sc*(h-n*pb)).sum();V=pb*(1-pb)*((n*sc**2).sum()-((n*sc).sum())**2/N)
    if V<=0:return 0.0,1.0
    z=T/sqrt(V);return float(z),float(0.5*(1-erf(z/sqrt(2))))
ORD={'I35_NOT_SUPPORTED':0,'COPY_NOT_FUNCTION':1,'HC_UNDERPOWERED':2,'UNDERPOWERED':3,'I35_SUPPORTED':4}   # H-3: HC_UNDERPOWERED między NOT_SUPPORTED a UNDERPOWERED
def weaker(a,b):return min(a,b,key=lambda v:ORD[v])
# ------------------------------------------------------------------ syntetyczne modele smoke (I35_SMALL)
def make_smoke_models(seed=0):
    """rodzic: losowy Qwen3.5 8 warstw (d 64, ff 48, słownik prawdziwego tokenizera Qwen3.5); dziecko 16 warstw (ff 64) zbudowane
    z rodzica wg mapy '0-1:0;2-5:0,4,8;6-7:8': kopia warstwy + szum (slot 0 silny, +4 średni, +8 słaby, jak w 27B: kopia +32
    najbliższa), nowe neurony 48..63 = kopie 0..15 (bliźniaki). Zapis w models/_I35smoke_{parent,child} + tokenizer."""
    import torch,shutil
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from atlas.stream_qwen35 import tiny_config,tiny_model
    tok_src=ROOT/'models'/'Qwen3.5-0.8B-Base'
    from transformers import AutoTokenizer
    V=len(AutoTokenizer.from_pretrained(tok_src));V=((V+63)//64)*64
    cp=tiny_config(n_layers=8,hidden=64,ff=48,vocab=V);cc=tiny_config(n_layers=16,hidden=64,ff=64,vocab=V)
    P=tiny_model(cp,seed);C=tiny_model(cc,seed+1);g=torch.Generator().manual_seed(seed+7)
    dm=parse_spec('0-1:0;2-5:0,4,8;6-7:8');noise={0:1.5,4:0.6,8:0.15}
    sp=P.state_dict();sc=C.state_dict()
    with torch.no_grad():
        for k in ('model.embed_tokens.weight','model.norm.weight','lm_head.weight'):sc[k].copy_(sp[k])
        for l,cs in dm.items():
            for c in cs:
                off=c-l;a=noise[off] if len(cs)>1 else 0.3
                for k,v in sp.items():
                    pre=f'model.layers.{l}.'
                    if not k.startswith(pre):continue
                    kc=f'model.layers.{c}.'+k[len(pre):];w=sc[kc]
                    if 'mlp.gate_proj' in k or 'mlp.up_proj' in k:
                        w[:48]=v;w[48:]=v[:16]
                    elif 'mlp.down_proj' in k:
                        w[:,:48]=v/len(cs);w[:,48:]=v[:,:16]*0.5/len(cs)
                    else:w.copy_(v)
                    if v.dim()==2:w.add_(a*v.std()*torch.randn(w.shape,generator=g))
    for nm,m in (('_I35smoke_parent',P),('_I35smoke_child',C)):
        d=ROOT/'models'/nm;d.mkdir(parents=True,exist_ok=True);m.save_pretrained(d,safe_serialization=True)
        for f in ('tokenizer.json','tokenizer_config.json','vocab.json','merges.txt'):
            if (tok_src/f).exists():shutil.copy(tok_src/f,d/f)
    log('smoke models written',V)
# ------------------------------------------------------------------ S3: Stream35 vs HF (obcięty model, podzbiór słownika)
def s3_check(name,n_layers=4,tol=1e-2):
    """S3 bez ładowania całego modelu: HF Qwen3_5ForCausalLM z n_layers pierwszymi warstwami i słownikiem ograniczonym do
    tokenów 4 promptów + 256 losowych (embed/lm_head = te wiersze) vs Stream35.run(layers=range(n_layers)) na tych samych
    wierszach lm_head. Zapis: O/s3_<name>.json. Dla 27B: forward 27B -> dopuszczalny dopiero po zamrożeniu predykcji (S5)."""
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M
    from atlas.stream_qwen35 import Stream35
    if name==CHILD and not SMALL:
        if not FULL_PRED_F.exists():raise SystemExit('REFUSE: S3 na 27B to forward 27B -- dopiero po zamrożeniu I35/prediction.json')
        log_child_forward(f's3 {name}')
    S=Stream35(model_dir(name));sh=tokenizer_shim(name)
    texts=['The keys to the cabinet','She said that he','Paris is the capital of','The opposite of hot is']
    ids=[sh.ids([t])[0] for t in texts];g=torch.Generator().manual_seed(0)
    Vn=S.W.shape(S.hkey)[0];sub=sorted(set(sum(ids,[]))|set(torch.randint(0,Vn,(256,),generator=g).tolist()))
    remap={t:i for i,t in enumerate(sub)}
    import copy;cfg=copy.deepcopy(S.cfg);cfg.num_hidden_layers=n_layers;cfg.layer_types=S.cfg.layer_types[:n_layers];cfg.vocab_size=len(sub);cfg.tie_word_embeddings=False
    hf=M.Qwen3_5ForCausalLM(cfg).eval().float();sd=hf.state_dict();ix=torch.tensor(sub)
    with torch.no_grad():
        for k in sd:
            if k=='model.embed_tokens.weight':sd[k].copy_(S.W.rows(S.pre+'embed_tokens.weight',ix))
            elif k=='lm_head.weight':sd[k].copy_(S.W.rows(S.hkey,ix))
            elif k=='model.norm.weight':sd[k].copy_(S.W.get(S.pre+'norm.weight'))
            else:sd[k].copy_(S.W.get(S.pre+k[len('model.'):]))
    res=[]
    for x in ids:
        lg,_=S.run(torch.tensor(x),layers=range(n_layers));a=lg[ix]
        with torch.no_grad():b=hf(torch.tensor([[remap[t] for t in x]])).logits[0,-1]
        res.append(dict(maxdiff=float((a-b).abs().max()),argmax_same=bool(int(a.argmax())==int(b.argmax()))))
    ok=all(r['maxdiff']<tol and r['argmax_same'] for r in res)
    # H-2: ścieżka biegu -- run_variants (batch, S.zero, plasterki) vs run(hook) na 2 wierszach i SAStreamer (capture) vs hak, n_layers warstw
    from atlas.stream_qwen35 import run_variants,_LazyEmb,_SAW
    lt=S.cfg.layer_types[:n_layers];gl=lt.index('linear_attention');fl=lt.index('full_attention') if 'full_attention' in lt else None
    rows2=[dict(task='s3',ids=ids[0],pos_id=ids[0][-1],neg_id=ids[0][0]),dict(task='s3',ids=ids[0][::-1],pos_id=ids[0][0],neg_id=ids[0][-1])]
    V=[('s3','gdn',{gl:[5]})]+([('s3','full',{fl:[7]})] if fl is not None else [])
    L_old=S.L;S.L=n_layers
    try:Rv=run_variants(S,rows2,V,chunk_rows=2,log=lambda *a:None)
    finally:S.L=L_old
    vd=[]
    for i,r in enumerate(rows2):
        lg,_=S.run(torch.tensor(r['ids']),layers=range(n_layers));vd.append(abs(Rv[('s3','base')][i]-float(lg[r['pos_id']]-lg[r['neg_id']])))
        for _,lab,z in V:
            (l,ns),=z.items();lg,_=S.run(torch.tensor(r['ids']),hook=dict(layer=l,neuron=ns[0]),layers=range(n_layers))
            vd.append(abs(Rv[('s3',lab)][i]-float(lg[r['pos_id']]-lg[r['neg_id']])))
    A=type('A',(),{})();A.S=S;A.W=_SAW(A);emb=_LazyEmb(S);h=emb(torch.tensor([rows2[0]['ids']]));S.mode='capture';cap=None
    for l in range(n_layers):
        A.W.layer_sd(l);S.cur=l;h=S.step(h)
        if l==gl:cap=S.cap[0,5].clone()
    S.mode=None;hk=dict(layer=gl,neuron=5,zero=False);S.run(torch.tensor(rows2[0]['ids']),hook=hk,layers=range(n_layers))
    sa_cap=float(abs(cap-hk['act']));sa_hid=float((S.final_norm(h[0,-1])-S.run(torch.tensor(rows2[0]['ids']),layers=range(n_layers))[1]).abs().max())
    ok2=max(vd)<tol and sa_cap<tol and sa_hid<tol
    out=dict(model=name,n_layers=n_layers,vocab_subset=len(sub),rows=res,tol=tol,run_variants_maxdiff=max(vd),sa_capture_diff=sa_cap,sa_hidden_maxdiff=sa_hid,
             variants=[(a,b,{str(k):v for k,v in z.items()}) for a,b,z in V],PASS=bool(ok and ok2),code_sha_stream=sha_file(ROOT/'atlas'/'stream_qwen35.py'))
    save(O/f's3_{name}.json',out);log('S3',out);return out['PASS']
def require_s3(name):
    """H-2: odmowa startu bez O/s3_<name>.json z PASS (i z bieżącym stream_qwen35.py)."""
    r=load(O/f's3_{name}.json')
    if not r or not r.get('PASS') or 'run_variants_maxdiff' not in r:raise SystemExit(f'REFUSE S3: brak {O}/s3_{name}.json z PASS (python -m atlas.heavy_I35_common --s3 {name})')
    if r.get('code_sha_stream')!=sha_file(ROOT/'atlas'/'stream_qwen35.py'):raise SystemExit('REFUSE S3: s3 liczony innym stream_qwen35.py')
    return r
# ------------------------------------------------------------------ selftest
def selftest():
    assert len([c for l in range(32) for c in parse_spec('0-7:0;8-23:0,16,32;24-31:32')[l]])==64
    dm=parse_spec('0-7:0;8-23:0,16,32;24-31:32');allc=sorted(c for cs in dm.values() for c in cs);assert allc==list(range(64)),allc
    if not SMALL:
        assert child_layers(3)==[3] and child_layers(8)==[8,24,40] and child_layers(23)==[23,39,55] and child_layers(24)==[56] and child_layers(31)==[63]
        assert twin(5119)==5119+12288 and twin(5120) is None
    tp=['full_attention' if i%4==3 else 'linear_attention' for i in range(32)];tc=['full_attention' if i%4==3 else 'linear_attention' for i in range(64)]
    assert check_layer_types(tp,tc,'0-7:0;8-23:0,16,32;24-31:32')['ok']
    assert not check_layer_types(tp,tc,'0-7:0;8-23:0,15,32;24-31:32')['ok']
    assert select_slot({8:0.1,24:0.5,40:0.4})==24 and select_slot({8:0.5,24:0.5})==24
    ref=load(REF_LINEAGE)
    if ref:
        r=check_map(ref,'0-7:0;8-23:0,16,32;24-31:32');assert r['verdict']=='MAP_CONFIRMED',r['bad']
        weak={'layers':[dict(x,best_diag=x['best_diag']*0.3) for x in ref['layers']]}
        assert check_map(weak,'0-7:0;8-23:0,16,32;24-31:32',ref=ref)['verdict']=='MAP_NOT_CONFIRMED'
        shifted={'layers':[dict(x,offset=x['offset']+1) if x['la']==12 else x for x in ref['layers']]}
        assert check_map(shifted,'0-7:0;8-23:0,16,32;24-31:32')['verdict']=='MAP_NOT_CONFIRMED'
    sl={'layers':[dict(la=2,best_lb=2,offset=0,best_diag=0.3,null_at_best=0.01)],'slots':[dict(la=2,cl=2,cos_gate=0.3,null_gate=0.01)],'slots_complete':False}
    assert check_map(sl,'0-7:0;8-23:0,16,32;24-31:32')['verdict']=='MAP_CONFIRMED'
    sl['slots'][0]['cos_gate']=0.02;assert check_map(sl,'0-7:0;8-23:0,16,32;24-31:32')['verdict']=='MAP_NOT_CONFIRMED'
    assert list(holm([0.001,0.04,0.03]))==[True,False,False]
    z,p=cochran_armitage([1,3,6],[10,10,10]);assert p<0.05 and z>0
    z,p=cochran_armitage([6,3,1],[10,10,10]);assert p>0.9
    assert fisher_greater(5,5,0,5)<0.01 and fisher_greater(0,5,5,5)>0.99
    assert weaker('I35_SUPPORTED','UNDERPOWERED')=='UNDERPOWERED' and weaker('COPY_NOT_FUNCTION','I35_NOT_SUPPORTED')=='I35_NOT_SUPPORTED'
    rng=np.random.default_rng(0);bl=list(np.repeat(np.arange(6),4));dp=rng.normal(0.5,0.1,24);dc=rng.normal(0,0.1,(3,24))
    assert boot_p(dp,dc,bl,1,B=200)<0.02 and boot_p(dp,dc,bl,-1,B=200)>0.9
    assert set(HELDOUT_NEAR)&set(USED_BEFORE)==set() and set(HELDOUT_FAR)&set(USED_BEFORE)==set()
    assert set(HELD_CONTRAST)==set(HELDOUT)
    print('SELFTEST heavy_I35_common OK');return True
if __name__=='__main__':
    if '--selftest' in sys.argv:lowprio(1,idle=True);sys.exit(0 if selftest() else 1)
    elif '--make-smoke-models' in sys.argv:lowprio(1,idle=True);make_smoke_models()
    elif '--s3' in sys.argv:
        i=sys.argv.index('--s3');lowprio(2);sys.exit(0 if s3_check(sys.argv[i+1],int(sys.argv[i+2]) if len(sys.argv)>i+2 else 4) else 1)
    else:print(__doc__)

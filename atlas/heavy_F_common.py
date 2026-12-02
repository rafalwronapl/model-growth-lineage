"""FAMILIES (18.11.2026, przygotowanie; NIC nie uruchomiono na modelach). Wspólne definicje dla 3 par depth up-scaling:
Falcon3-7B-Base -> Falcon3-10B-Base, Yi-6B -> Yi-9B, Mistral-7B-v0.1 -> SOLAR-10.7B-v1.0 (kolejność wg
docs/audyty_2026-11-18/FABLE_PODSUMOWANIE_PROGRAMU.md §5 p.11; protokół: analysis/families_20261118/PREREG_<para>.md).

- PAIRS, ORDER.
- Mapa warstw rodzic -> kopie w dziecku WYŁĄCZNIE z dus_map_<para>.json (zmierzona z wag, verify_dus_map*.py), nie z hipotezy
  PLAN.md: kopia = warstwa dziecka j z best_parent==l i gate_cos >= MAP_MIN; kopia SŁABA gdy gate_cos < STRONG (opis/flaga).
  Warstwy dziecka bez rodzica (gate_cos < MAP_MIN; Falcon3: dziecko 21-30) = NEW_LAYERS (nowe, nie kopie).
- install(): podmiana SA.Streamer na StreamerL (atlas/stream_atlas_llama.py) — bez tego biasy q/k/v byłyby po cichu losowe.
- rows(): zadania held-out Testu I (heavy_I_common.HELDOUT/HELD_CONTRAST), build(version=3)+select_rows(hash,battery 3,rng 11),
  48 FIT + 48 TEST na zadanie — identyczna procedura jak heavy_I_common.rows.
- check_tokenizers(pair): równość ids wiersz po wierszu rodzic/dziecko + digest split (Mistral i SOLAR ładują się innymi klasami).
- which_copy_rules(pair,l,n): prognoza z wag "która kopia przejmuje": reguła NAJGŁĘBSZA vs reguła MAX cos(gate_rodzica, gate_kopii)
  per neuron (wiersz gate_proj n; czytane seek/read bez mmap).
- confirmed(): JEDNA reguła = atlas.stream_atlas (|eff|>=0.25 i >=10*ctrl_max i sign_agree>=0.8, lub efekt klasy >= max(0.25,10*ctrl));
  tu tylko re-eksport jako funkcja na słowniku wyniku, by prognoza/ablacja/atlas liczyły to samo.
- last-layer exclusion: komórki w ostatniej warstwie (rodzica lub dziecka) NIE wchodzą do kompensacji (lekcja recenzji 18.11).
Dry test: python -m atlas.heavy_F_common --dry  (tylko JSON-y map + tokenizery; 0 wag modeli w RAM).
"""
import os,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
FAM=Path(os.environ['F_FAM_DIR']) if os.environ.get('F_FAM_DIR') else ROOT/'analysis'/'families_20261118'   # F_FAM_DIR: tylko testy syntetyczne (heavy_F_selftest)
PAIRS={'Falcon3':('Falcon3-7B-Base','Falcon3-10B-Base'),'Yi':('Yi-6B','Yi-9B'),'SOLAR':('Mistral-7B-v0.1','SOLAR-10.7B-v1.0')}
ORDER=['Yi','SOLAR','Falcon3']   # recenzja Fable 18.11 H1
MAP_MIN=0.20      # null gate_cos ~0.01 (dus_map Falcon3 dziecko 21-30); kopie prawdziwe 0.76-0.94
STRONG=0.60       # poniżej: kopia słaba (Falcon3: dziecko 20<-19 0.42, 31<-20 0.34) — raportowana osobno
PER_TASK=48;K=4;N_CTRL_ATLAS=5
ATLAS_ABS=0.25;ATLAS_X=10;ATLAS_SIGN=0.8
def sha_obj(o):return hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,default=str).encode()).hexdigest()
def sha_file(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def model_dir(name):return (Path(os.environ['F_MODELS_DIR']) if os.environ.get('F_MODELS_DIR') else ROOT/'models')/name   # F_MODELS_DIR: tylko testy syntetyczne
# ------------------------------------------------------------------ mapy warstw (z wag)
def load_map(pair):
    f=FAM/f'dus_map_{pair}.json'
    if not f.exists():raise FileNotFoundError(f'{f} brak — najpierw verify_dus_map_lean.py {pair}')
    d=json.load(open(f,encoding='utf-8'))
    copies={};new=[]
    for r in d['layers']:
        if r['gate_cos']>=MAP_MIN:copies.setdefault(r['best_parent'],[]).append(dict(child=r['child'],gate_cos=r['gate_cos'],weak=r['gate_cos']<STRONG))
        else:new.append(r['child'])
    LA=json.load(open(model_dir(PAIRS[pair][0])/'config.json'))['num_hidden_layers']
    LB=json.load(open(model_dir(PAIRS[pair][1])/'config.json'))['num_hidden_layers']
    for l in copies:copies[l].sort(key=lambda c:c['child'])
    return dict(pair=pair,LA=LA,LB=LB,copies=copies,new_layers=new,missing_parent=[l for l in range(LA) if l not in copies],
                sha=sha_file(f),n_two=sum(len(v)>=2 for v in copies.values()),n_two_strong=sum(sum(not c['weak'] for c in v)>=2 for v in copies.values()))
def child_layers(M,l,strong_only=True):return [c['child'] for c in M['copies'].get(l,[]) if not (strong_only and c['weak'])]
def deepest(M,l,strong_only=True):
    c=child_layers(M,l,strong_only);return max(c) if c else None
def is_last(M,l=None,j=None):return (l is not None and l==M['LA']-1) or (j is not None and j==M['LB']-1)
def comp_eligible(M,l):
    """komórka rodzica w warstwie l wchodzi do kompensacji (Q1) tylko gdy ani l, ani żadna kopia nie jest ostatnią warstwą."""
    return not is_last(M,l=l) and all(not is_last(M,j=j) for j in child_layers(M,l))
def dup_layers(M,strong_only=True):return sorted(l for l in M['copies'] if len(child_layers(M,l,strong_only))>=2)
# ------------------------------------------------------------------ wagi bez mmap (os error 1455 przy pełnym RAM)
_DT=None
class RawW:
    def __init__(s,name):
        import torch
        global _DT;_DT={'BF16':(torch.bfloat16,2),'F16':(torch.float16,2),'F32':(torch.float32,4)}
        s.k={}
        for f in sorted(model_dir(name).glob('*.safetensors')):
            with open(f,'rb') as h:
                n=int.from_bytes(h.read(8),'little');hd=json.loads(h.read(n))
            for k,v in hd.items():
                if k!='__metadata__':s.k[k]=(str(f),8+n,v)
    def row(s,k,i):
        import torch
        f,base,v=s.k[k];dt,sz=_DT[v['dtype']];per=sz*v['shape'][1]
        with open(f,'rb') as h:
            h.seek(base+v['data_offsets'][0]+per*i);buf=bytearray(h.read(per))
        return torch.frombuffer(buf,dtype=dt).float().clone()
def which_copy_rules(pair,M,cells,wp=None,wc=None):
    """cells: [(l,n)] rodzica z >=2 silnymi kopiami. Zwraca dla każdej: deepest, max_cos (gate wiersz n), cos per kopia, rules_differ.
    Liczone wyłącznie z wag, PRZED jakimkolwiek forwardem dziecka (zamrażane w prediction)."""
    import torch
    wp=wp or RawW(PAIRS[pair][0]);wc=wc or RawW(PAIRS[pair][1]);out=[]
    for l,n in cells:
        ch=child_layers(M,l)
        if len(ch)<2:continue
        g=wp.row(f'model.layers.{l}.mlp.gate_proj.weight',n)
        cs={j:float(torch.nn.functional.cosine_similarity(g,wc.row(f'model.layers.{j}.mlp.gate_proj.weight',n),0)) for j in ch}
        mx=max(cs,key=cs.get);dp=max(ch)
        out.append(dict(l=l,n=n,copies=ch,cos=cs,deepest=dp,max_cos=mx,rules_differ=mx!=dp))
    return out
# ------------------------------------------------------------------ jedna reguła confirmed() (kopia z stream_atlas w.196-201)
def confirmed(eff,sign_agree,ctrl_max,by_class):
    cm=float(ctrl_max)
    return bool((abs(eff)>=ATLAS_ABS and abs(eff)>=ATLAS_X*cm and sign_agree>=ATLAS_SIGN) or
                max(abs(v) for v in by_class.values())>=max(ATLAS_ABS,ATLAS_X*cm))
def confirmed_entry(d):return confirmed(d['effect'],d['sign_agree'],d['ctrl_max'],d['by_class'])
# ------------------------------------------------------------------ statystyka: Clopper-Pearson, UNDERPOWERED
def clopper_pearson(k,n,a=0.05):
    from scipy.stats import beta
    if n==0:return (0.0,1.0)
    lo=0.0 if k==0 else float(beta.ppf(a/2,k,n-k+1));hi=1.0 if k==n else float(beta.ppf(1-a/2,k+1,n-k))
    return (lo,hi)
# ------------------------------------------------------------------ streamer / zadania
def install():
    from atlas import stream_atlas_llama as SL
    return SL.install()
def rows(sh):
    from atlas import stream_atlas as SA
    from atlas.tasks import build
    from atlas.heavy_I_common import HELDOUT,HELD_CONTRAST
    SA.CONTRAST=dict(HELD_CONTRAST)
    rr=[r for r in build(sh,max_per_task=PER_TASK*2,tasks=HELDOUT,version=3)]
    for r in rr:r['ids']=sh.ids([r['text']])[0]
    fit,test,info=SA.select_rows(rr,PER_TASK,np.random.default_rng(11),'hash',3)
    return fit,test,info
def tok_files(name):
    d=model_dir(name);return {f.name:sha_file(f) for f in sorted(d.iterdir()) if f.name in('tokenizer.json','tokenizer.model','tokenizer_config.json','special_tokens_map.json')}
def check_tokenizers(pair):
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    a,b=PAIRS[pair];R={}
    for m in(a,b):
        tok=AutoTokenizer.from_pretrained(str(model_dir(m)));sh=Shim(tok)
        fit,test,info=rows(sh)
        R[m]=dict(cls=type(tok).__name__,n_fit=len(fit),n_test=len(test),
                  ids=[(r['task'],r['text'],r['ids'],r['pos_id'],r.get('neg_id')) for r in fit+test],info=info,files=tok_files(m))
    same_ids=R[a]['ids']==R[b]['ids'];same_info=sha_obj(R[a]['info'])==sha_obj(R[b]['info'])
    per_task={}
    for t,_,_,_,_ in R[a]['ids']:per_task[t]=per_task.get(t,0)+1
    return dict(pair=pair,parent_cls=R[a]['cls'],child_cls=R[b]['cls'],n_rows=len(R[a]['ids']),per_task_fit_test=per_task,
                ids_equal=same_ids,split_info_equal=same_info,rows_sha=sha_obj(R[a]['ids']),tok_files={a:R[a]['files'],b:R[b]['files']})
def dry():
    rep={}
    for p in ORDER:
        e=dict()
        try:
            M=load_map(p);e['map']=dict(sha=M['sha'],LA=M['LA'],LB=M['LB'],n_two=M['n_two'],n_two_strong=M['n_two_strong'],
                new_layers=M['new_layers'],missing_parent=M['missing_parent'],dup_layers_strong=dup_layers(M),
                weak=[(l,c['child'],round(c['gate_cos'],2)) for l,v in M['copies'].items() for c in v if c['weak']],
                comp_excluded=[l for l in M['copies'] if not comp_eligible(M,l)])
        except FileNotFoundError as x:e['map']=str(x)
        e['tok']=check_tokenizers(p);rep[p]=e
        print(p,json.dumps({k:(v if k!='tok' else {kk:vv for kk,vv in v.items() if kk!='tok_files'}) for k,v in e.items()},ensure_ascii=False),flush=True)
    assert clopper_pearson(8,10)[0]<0.8<clopper_pearson(8,10)[1]
    assert confirmed(0.3,0.9,0.01,{'a':0.3}) and not confirmed(0.3,0.9,0.05,{'a':0.3})
    (FAM/'dry_F_common.json').write_text(json.dumps(rep,indent=1,ensure_ascii=False),encoding='utf-8')
    return rep
if __name__=='__main__':
    sys.path.insert(0,str(ROOT))
    if '--dry' in sys.argv:dry()
# ------------------------------------------------------------------ Runda 2 (agent preregu, 18.11 wieczór): dopiski, nic nie zmienione powyżej
def is_penult(M,l=None,j=None):return (l is not None and l==M['LA']-2) or (j is not None and j==M['LB']-2)
def penult_flag(M,l):
    """L3: komórka dotyka warstwy przedostatniej (rodzica lub kopii) -> wynik Q1 raportowany z i bez."""
    return is_penult(M,l=l) or any(is_penult(M,j=j) for j in child_layers(M,l))
def check_confirmed_on_atlases():
    """M4: confirmed() z tego modułu == pole 'confirmed' zapisane w atlasach Testu I (0 modeli)."""
    import glob;n=bad=0
    for f in glob.glob(str(ROOT/'analysis'/'atlas'/'heavy_1110'/'I'/'*_atlasI.json')):
        for k,d in json.load(open(f,encoding='utf-8'))['results'].items():
            n+=1;bad+=int(confirmed_entry(d)!=d['confirmed'])
    return dict(n=n,mismatch=bad)
def texts_vs_testI(pair):
    """M2: czy TEKSTY wierszy (nie ids) pary są te same co w Teście I (tokenizer Qwen2.5-14B)."""
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    q=rows(Shim(AutoTokenizer.from_pretrained(str(model_dir('Qwen2.5-14B')))))
    f=rows(Shim(AutoTokenizer.from_pretrained(str(model_dir(PAIRS[pair][0])))))
    tq={r['text'] for r in q[0]+q[1]};tf={r['text'] for r in f[0]+f[1]}
    return dict(same=tq==tf,n_qwen=len(tq),n_pair=len(tf),intersection=len(tq&tf))

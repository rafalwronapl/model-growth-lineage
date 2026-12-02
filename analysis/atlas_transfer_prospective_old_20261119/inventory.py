"""Inwentarz skażenia (CPU, bez modeli): które zadania baterii v3 i które neurony były już mierzone w parach
Qwen2.5 14B->32B i Qwen3 14B->32B. Skanuje JSON (<200 MB) w analysis/ i data/, których ścieżka nazywa model pary, oraz wszystkie JSON w analysis/atlas/,
atlas_transfer_full_20261118/ i data/paper_L/, gdy pole model/parent/child wskazuje model pary. Zadanie = nazwa w cudzysłowie albo prefiks klucza 'task|' (jak heavy_I_common._mentions).
Neurony = wzorzec L<l>N<n> w plikach tych modeli (zbiór per model, sha per plik). Wynik: inventory.json."""
import re,json,glob,hashlib,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from atlas.tasks import generate_v3
V3=sorted({r['task'] for r in generate_v3()})
MODELS={'Qwen2.5-14B':r'Qwen2\.5-14B','Qwen2.5-32B':r'Qwen2\.5-32B','Qwen3-14B':r'Qwen3-14B','Qwen3-32B':r'Qwen3-32B'}
MODEL_ALIASES={'Qwen2.5-14B':['Qwen2.5-14B','Qwen__Qwen2.5-14B'],'Qwen2.5-32B':['Qwen2.5-32B','Qwen__Qwen2.5-32B'],
               'Qwen3-14B':['Qwen3-14B'],'Qwen3-32B':['Qwen3-32B']}
SHAPE={'Qwen2.5-14B':(48,13824),'Qwen2.5-32B':(64,27648),'Qwen3-14B':(40,17408),'Qwen3-32B':(64,25600)}
NEU=re.compile(r'L(\d{1,2})N(\d{1,5})')
# Fałszywe trafienia rozstrzygnięte ręcznie (recenzja Fable 19.11 + odczyt): plik wymienia model pary, ale nowe zadania dotyczą
# innych modeli. HYGIENE.json = flagi baterii małych modeli; heavy_1116/I35/* = para Qwen3.5 9B->27B (lista plików ekspozycji
# nazywa Qwen3-14B). Raport zawiera wynik surowy (task_use_raw) i rozstrzygnięty (task_use, unused_by_pair).
MANUAL_FP={'analysis/atlas/HYGIENE.json':'flagi baterii małych modeli','analysis/atlas/heavy_1116/I35/prediction.json':'para Qwen3.5 (I35)',
           'analysis/atlas/heavy_1116/I35/predict_ckpt.json':'para Qwen3.5 (I35)'}
def mentions(txt,t):return bool(re.search(r'["\']'+re.escape(t)+r'(["\']|\|)',txt))
def main(out=None):
    # 1) every JSON whose PATH names a pair model (whole analysis/ + data/); 2) content check only in atlas dirs
    fs=[]
    for base in ('analysis','data'):
        for dp,dn,fn in os.walk(ROOT/base):
            for x in fn:
                if not x.endswith('.json'):continue
                f=os.path.join(dp,x);r=f.replace(os.sep,'/')
                if 'atlas_transfer_prospective_old_20261119' in r:continue
                if any(a in r for al in MODEL_ALIASES.values() for a in al) or '/analysis/atlas/' in r or '/atlas_transfer_full_20261118/' in r or '/data/paper_L/' in r:
                    fs.append(f)
    fs=[f for f in fs if Path(f).stat().st_size<200e6]
    rep=dict(v3_tasks=V3,manual_false_positives=MANUAL_FP,task_use_raw={},files={},task_use={m:{} for m in MODELS},neurons={m:{} for m in MODELS})
    for f in sorted(fs):
        rel=os.path.relpath(f,ROOT).replace('\\','/')
        if '_smoke' in rel:continue
        try:b=Path(f).read_bytes();txt=b.decode('utf-8','ignore')
        except Exception:continue
        hit=[m for m,al in MODEL_ALIASES.items() if any(a in rel for a in al)]
        if not hit:   # model only in content: count when the file names exactly one pair model in a "model"/"parent"/"child" field
            hit=[m for m,rx in MODELS.items() if re.search(rx,txt)]   # review M1: model name anywhere in content
        if not hit:continue
        tasks=[t for t in V3 if mentions(txt,t)]
        rep['files'][rel]=dict(sha256=hashlib.sha256(b).hexdigest(),models=hit,tasks=tasks)
        for m in hit:
            for t in tasks:
                rep['task_use_raw'].setdefault(m,{}).setdefault(t,[]).append(rel)
                if rel not in MANUAL_FP:rep['task_use'][m].setdefault(t,[]).append(rel)
            L,FF=SHAPE[m]
            for l,n in NEU.findall(txt):   # review M2: keep only coordinates valid for this model (layers, MLP width)
                if int(l)<L and int(n)<FF:rep['neurons'][m].setdefault(f'L{int(l)}N{int(n)}',set()).add(rel)
    rep['neurons']={m:{k:sorted(v) for k,v in d.items()} for m,d in rep['neurons'].items()}
    rep['unused_by_pair']={p:[t for t in V3 if not rep['task_use'][a].get(t) and not rep['task_use'][b].get(t)]
                           for p,(a,b) in {'Qwen2.5':('Qwen2.5-14B','Qwen2.5-32B'),'Qwen3':('Qwen3-14B','Qwen3-32B')}.items()}
    rep['n_neurons']={m:len(d) for m,d in rep['neurons'].items()}
    rep['task_use_count']={m:{t:len(v) for t,v in d.items()} for m,d in rep['task_use'].items()}
    p=Path(out or Path(__file__).with_name('inventory.json'));tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(rep,ensure_ascii=False,indent=1),encoding='utf-8');os.replace(tmp,p)
    print(json.dumps(dict(unused=rep['unused_by_pair'],use=rep['task_use_count'],n_neurons=rep['n_neurons'],n_files=len(rep['files'])),indent=1))
if __name__=='__main__':main()

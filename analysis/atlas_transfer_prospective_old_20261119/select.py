"""Deterministyczny dobór neuronów rodzica (PREREG §4 N2, recenzja Fable H3). Czysta funkcja: macierze przesiewu -> A, S, kontrole.
Wejście na zadanie: dla[L,ff] (średnie DLA na FIT), con[L,ff] albo None (kontrast None), pair, task.
- A: top-K |DLA| + top-K CON (np.argsort stabilny na -|DLA| / -CON, jak stream_atlas.py w.148–152), deduplikacja.
- ranga przesiewu s = min(ranga |DLA|, ranga CON) (1 = najlepsza; remisy: stabilny argsort po indeksie płaskim l*ff+n); bez CON s = ranga |DLA|.
- kwartyl głębokości q = floor(4*l/L) (Qwen2.5-14B: 12 warstw/kwartyl, Qwen3-14B: 10).
- pasma: R1 s∈[5,64], R2 s∈[65,2048]; 8 komórek (q × pasmo) × 2 neurony, bez neuronów z A; w komórce kandydaci posortowani (l,n),
  losowanie bez zwracania random.Random(int(sha256(f'{pair}|{task}|20261119')[:16],16)).sample, komórki w kolejności (q, pasmo).
  Komórka z <2 kandydatami: bierzemy wszystkich, BEZ uzupełniania z innych komórek; liczności raportowane.
- kontrole rodzica: 5 na kwartyl (20/zadanie; recenzja N4), losowe (l,n) z warstw kwartyla, poza A∪S i poza s<=2048, tym samym generatorem po S.
Zapis: dict(A=[(l,n,src)], S=[(l,n,q,band,s)], controls=[(l,n,q)], cell_counts={...})."""
import hashlib,random,json,sys
import numpy as np
K=4;BANDS={'R1':(5,64),'R2':(65,2048)};PER_CELL=2;CTRL_PER_Q=5;SEED_TAG='20261119'
def ranks_desc(x):
    o=np.argsort(-x.ravel(),kind='stable');r=np.empty(o.size,dtype=np.int64);r[o]=np.arange(1,o.size+1);return r.reshape(x.shape)
def select(dla,con,pair,task):
    L,ff=dla.shape;A=[];seen=set()
    for k in np.argsort(-np.abs(dla).ravel(),kind='stable')[:K]:
        t=(int(k//ff),int(k%ff))
        if t not in seen:seen.add(t);A.append((*t,'dla'))
    if con is not None:
        for k in np.argsort(-con.ravel(),kind='stable')[:K]:
            t=(int(k//ff),int(k%ff))
            if t not in seen:seen.add(t);A.append((*t,'con'))
    s=ranks_desc(np.abs(dla))
    if con is not None:s=np.minimum(s,ranks_desc(con))
    rng=random.Random(int(hashlib.sha256(f'{pair}|{task}|{SEED_TAG}'.encode()).hexdigest()[:16],16))
    S=[];counts={}
    for q in range(4):
        layers=[l for l in range(L) if (4*l)//L==q]
        for b,(lo,hi) in BANDS.items():
            cand=[(l,int(n)) for l in layers for n in np.nonzero((s[l]>=lo)&(s[l]<=hi))[0] if (l,int(n)) not in seen]
            cand.sort();pick=rng.sample(cand,min(PER_CELL,len(cand)));pick.sort()
            counts[f'q{q}|{b}']=dict(available=len(cand),picked=len(pick))
            for l,n in pick:S.append((l,n,q,b,int(s[l,n])));seen.add((l,n))
    ctrl=[]
    for q in range(4):
        layers=[l for l in range(L) if (4*l)//L==q];got=0
        while got<CTRL_PER_Q:
            l=rng.choice(layers);n=rng.randrange(ff)
            if (l,n) in seen or s[l,n]<=2048:continue
            seen.add((l,n));ctrl.append((l,n,q));got+=1
    return dict(A=A,S=S,controls=ctrl,cell_counts=counts)
def selftest():
    rng=np.random.default_rng(0);L,ff=48,512
    dla=rng.normal(0,1,(L,ff));dla[40:]*=5;con=np.abs(rng.normal(0,1,(L,ff)))
    a=select(dla,con,'Qwen2.5','t');b=select(dla.copy(),con.copy(),'Qwen2.5','t')
    assert a==b,'nie deterministyczne'
    assert len(a['A'])<=8 and len(a["controls"])==20 and all(x[4]>=5 for x in a['S'])
    assert not ({(x[0],x[1]) for x in a['A']}&{(x[0],x[1]) for x in a['S']})
    c=select(dla,None,'Qwen2.5','t');assert len(c['A'])==4
    d=select(dla,con,'Qwen3','t');assert d['S']!=a['S'],'seed nie zależy od pary'
    # A identyczne z regułą stream_atlas (top-K po -|DLA| i -CON)
    top=set((int(k//ff),int(k%ff)) for k in np.argsort(-np.abs(dla).ravel())[:4])|set((int(k//ff),int(k%ff)) for k in np.argsort(-con.ravel())[:4])
    assert top=={(x[0],x[1]) for x in a['A']}
    # pusta komórka: R1 skupione w ostatnich warstwach -> q0..q2 R1 puste, bez uzupełniania
    dla2=np.zeros((L,ff));dla2[44:]=rng.normal(0,10,(4,ff));dla2[:44]=rng.normal(0,0.001,(44,ff))
    e=select(dla2,None,'Qwen2.5','t');assert e['cell_counts']['q0|R1']['picked']==0 and len(e['S'])<16
    print('SELECT SELFTEST OK',json.dumps(dict(nS=len(a['S']),cells=a['cell_counts'],empty_case=len(e['S']))))
if __name__=='__main__':
    if sys.argv[1:]==['--selftest']:selftest()

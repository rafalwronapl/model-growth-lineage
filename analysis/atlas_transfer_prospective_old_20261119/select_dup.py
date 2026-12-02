"""Aneks DUP (PREREG_ANEKS_DUP.md §3): dodatkowy deterministyczny dobór jednostek rodzica w warstwach ZDUPLIKOWANYCH u dziecka.
Czysta funkcja, NIE zmienia select.select (zamrożony) ani jego generatora: osobny rng sha256(f'{pair}|{task}|DUP|20261119').
Warstwy dup rodzica: Qwen2.5 16..31, Qwen3 8..31 (mapa PREREG §4). Ranga s jak w select.py (min rangi |DLA| i CON; bez CON ranga |DLA|).
Kandydaci: l w warstwach dup, s w [5,256], poza A∪S∪kontrole z select.select; posortowani (l,n); losowanie bez zwracania
min(N_DUP, len) — bez uzupełniania. Zapis: dict(D=[(l,n,s)], available=int, picked=int)."""
import hashlib,random,json,sys
import numpy as np
N_DUP=6;BAND=(5,256);TAG='DUP|20261119'
def dup_layers(pair,L):return [l for l in range(L) if ((16<=l<32) if pair=='Qwen2.5' else (8<=l<32))]
def select_dup(dla,con,pair,task,sel):
    import importlib.util,pathlib
    sp=importlib.util.spec_from_file_location('sel_frozen_for_dup',pathlib.Path(__file__).with_name('select.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    L,ff=dla.shape;s=m.ranks_desc(np.abs(dla))
    if con is not None:s=np.minimum(s,m.ranks_desc(con))
    seen={(x[0],x[1]) for x in sel['A']}|{(x[0],x[1]) for x in sel['S']}|{(x[0],x[1]) for x in sel['controls']}
    cand=[(l,int(n)) for l in dup_layers(pair,L) for n in np.nonzero((s[l]>=BAND[0])&(s[l]<=BAND[1]))[0] if (l,int(n)) not in seen]
    cand.sort();rng=random.Random(int(hashlib.sha256(f'{pair}|{task}|{TAG}'.encode()).hexdigest()[:16],16))
    pick=sorted(rng.sample(cand,min(N_DUP,len(cand))))
    return dict(D=[(l,n,int(s[l,n])) for l,n in pick],available=len(cand),picked=len(pick))
def selftest():
    import importlib.util,pathlib
    sp=importlib.util.spec_from_file_location('sf',pathlib.Path(__file__).with_name('select.py'));m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
    rng=np.random.default_rng(0)
    for pair,L,lo,hi in (('Qwen2.5',48,16,32),('Qwen3',40,8,32)):
        dla=rng.normal(0,1,(L,512));dla[L-8:]*=5;con=np.abs(rng.normal(0,1,(L,512)))
        sel=m.select(dla,con,pair,'t');sel2=m.select(dla,con,pair,'t')
        a=select_dup(dla,con,pair,'t',sel);b=select_dup(dla.copy(),con.copy(),pair,'t',sel2)
        assert a==b and sel==sel2,'nie deterministyczne / zaburza select'
        assert a['picked']==6 and all(lo<=l<hi and 5<=s<=256 for l,n,s in a['D'])
        seen={(x[0],x[1]) for k in ('A','S','controls') for x in sel[k]};assert not seen&{(l,n) for l,n,_ in a['D']}
    dla=rng.normal(0,0.001,(48,512));dla[32:]=rng.normal(0,10,(16,512))   # rangi 5..256 tylko w warstwach shifted -> 0 kandydatów dup
    e=select_dup(dla,None,'Qwen2.5','t',m.select(dla,None,'Qwen2.5','t'));assert e['picked']==0 and e['available']==0
    print('SELECT_DUP SELFTEST OK',json.dumps(dict(a=a['picked'],avail=a['available'],empty_case=e['picked'])))
if __name__=='__main__':
    if sys.argv[1:]==['--selftest']:selftest()

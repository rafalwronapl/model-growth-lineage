"""Zadania ramienia N (test prospektywny przeniesienia atlasu, stare pary Qwen; PREREG.md w tym katalogu).
Sześć zadań z baterii v3 (atlas.tasks.generate_v3) nieużytych w atlasach par (inventory.json) + dwa zadania liczbowe
zdefiniowane tutaj, bo w Qwen ' 7' to 2 tokeny (addition/greater_than z v3 odpadają w filtrze jednotokenowym, task_check.json):
 - add1: 'a+b=' (a,b in 0..9, a+b<=9), pos = str(a+b) bez spacji (cyfra = 1 token w Qwen), neg = a+b+-1 (znak wg sha256 tekstu,
   w zakresie 0..9); 4 prefiksy; blok = nieuporządkowana para {a,b} (recenzja Fable H8: obie kolejności i prefiksy w jednym
   bloku); klasy lo (a+b<=4) / hi.
 - cmp_num: 'Is a greater than b? Answer:' (a,b in 10..89, a!=b), pos ' Yes'/' No'; blok = (dziesiątki a, dziesiątki b);
   klasy yes/no (jak OLMo cmp w analysis/olmo_rl_atlas_20261118/arith_tasks_dryrun.py, bez zmian treści).
rows(sh) = ta sama procedura co heavy_I_common.rows (select_rows hash, battery 3, rng 11, PER_TASK 48), z CONTRAST=NEW_CONTRAST.
Split FIT/TEST dla add1/cmp_num: tasks.split_v3 (stratyfikowany po klasach, deterministyczny sha256)."""
import sys,hashlib,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
FULL=['sva_that','pronoun_his','truefalse','cmp_num','animal_sound','add1','ioi','copy_seq']
REDUCED=['sva_that','animal_sound','add1','copy_seq']
TYPE={'sva_that':'składnia/zgodność (NEAR: sva_was/attractor)','pronoun_his':'zgodność rodzaju (NEAR: pronoun_so)',
      'truefalse':'tak/nie, inna forma (NEAR: yesno)','cmp_num':'tak/nie, domena liczbowa','animal_sound':'fakty',
      'add1':'arytmetyka jednocyfrowa','ioi':'rozumowanie/IOI','copy_seq':'kopiowanie/indukcja'}
NEW_CONTRAST={'sva_that':('sg','pl'),'pronoun_his':('female','male'),'truefalse':('true','false'),'cmp_num':('yes','no'),
              'animal_sound':None,'add1':('lo','hi'),'ioi':None,'copy_seq':('p3','p2')}
V3_TASKS=['sva_that','pronoun_his','truefalse','animal_sound','ioi','copy_seq']
PER_TASK=48
def _h(s):return int(hashlib.sha256(s.encode()).hexdigest(),16)
def gen_custom():
    R=[];E=lambda **k:dict(k,battery='v3new',cat='number')
    for a,b in itertools.product(range(10),range(10)):
        s=a+b
        if s>9:continue
        for pre in ('','Compute: ','Sum: ','Math: '):
            t=f'{pre}{a}+{b}=';d=1 if _h(t)%2 else -1
            if not 0<=s+d<=9:d=-d
            R.append(E(task='add1',block=f'{min(a,b)}|{max(a,b)}',text=t,pos=str(s),neg=str(s+d),cls='lo' if s<=4 else 'hi'))
    for a,b in itertools.product(range(10,90),range(10,90)):
        if a!=b:R.append(E(task='cmp_num',block=f'{a//10}|{b//10}',text=f'Is {a} greater than {b}? Answer:',
                           pos=' Yes' if a>b else ' No',neg=' No' if a>b else ' Yes',cls='yes' if a>b else 'no'))
    return R
def build_new(sh,tasks=FULL,max_per_task=PER_TASK*2):
    """build(version=3) for v3 tasks + custom rows with split_v3 and the same per-split block round-robin truncation."""
    import random
    from atlas.tasks import build,split_v3,_v3_order
    out=[r for r in build(sh,max_per_task=max_per_task,tasks=[t for t in tasks if t in V3_TASKS],version=3)]
    cu=[r for r in gen_custom() if r['task'] in tasks];sp=split_v3(cu);rng=random.Random(0);by={}
    for e in cu:
        p=sh.token_id(e['pos']);n=sh.token_id(e['neg'])
        if p is None or n is None or p==n:continue
        by.setdefault((e['task'],sp[(e['task'],e['block'])]),[]).append(dict(e,pos_id=p,neg_id=n,split=sp[(e['task'],e['block'])],ids=sh.ids([e['text']])[0]))
    for k,v in sorted(by.items()):
        rng.shuffle(v);bl={}
        for r in v:bl.setdefault(r['block'],[]).append(r)
        order=sorted(bl,key=lambda b:_v3_order(k[0],b));pick=[]
        for i in range(max(len(x) for x in bl.values())):
            pick+=[bl[b][i] for b in order if i<len(bl[b])]
            if len(pick)>=max_per_task:break
        out+=pick[:max_per_task]
    return out
def rows(sh,tasks=FULL):
    import numpy as np
    from atlas import stream_atlas as SA
    SA.CONTRAST=dict(NEW_CONTRAST)
    rr=build_new(sh,tasks)
    for r in rr:r['ids']=sh.ids([r['text']])[0]
    fit,test,info=SA.select_rows(rr,PER_TASK,np.random.default_rng(11),'hash',3)
    return fit,test,info
if __name__=='__main__':   # tokenizer-only dry check: rows/blocks/classes per task for both parents
    import json
    from transformers import AutoTokenizer
    class Sh:
        def __init__(s,p):s.tok=AutoTokenizer.from_pretrained(p)
        def token_id(s,w):
            i=s.tok(w,add_special_tokens=False)['input_ids'];return i[0] if len(i)==1 else None
        def ids(s,t):return [s.tok(x,add_special_tokens=False)['input_ids'] for x in t]
    rep={}
    for m in ('Qwen2.5-14B','Qwen2.5-32B','Qwen3-14B','Qwen3-32B'):
        fit,test,info=rows(Sh(str(ROOT/'models'/m)))
        rep[m]={t:dict(n_fit=sum(r['task']==t for r in fit),n_test=sum(r['task']==t for r in test),
                       test_blocks=len({r['block'] for r in test if r['task']==t}),
                       test_cls={c:sum(r['task']==t and r['cls']==c for r in test) for c in sorted({r['cls'] for r in test if r['task']==t})} if NEW_CONTRAST[t] else None,
                       digest_test=hashlib.sha256(json.dumps([r['text'] for r in test if r['task']==t]).encode()).hexdigest()[:16]) for t in FULL}
        if m=='Qwen2.5-14B':   # reguła wtórna H8: liczba bloków i wierszy TEST na klasę
            rep_cls={t:{c:(len({r['block'] for r in test if r['task']==t and r['cls']==c}),sum(r['task']==t and r['cls']==c for r in test))
                        for c in sorted({r['cls'] for r in test if r['task']==t})} for t in FULL}
    rep['class_rows']=rep_cls
    same={t:len({rep[m][t]['digest_test'] for m in rep if m!='class_rows'})==1 for t in FULL}
    rep['same_rows_all_models']=same
    Path(__file__).with_name('tasks_new_dry.json').write_text(json.dumps(rep,indent=1,ensure_ascii=False),encoding='utf-8')
    for t in FULL:print(t,{m:(rep[m][t]['n_fit'],rep[m][t]['n_test'],rep[m][t]['test_blocks']) for m in rep if m not in('same_rows_all_models','class_rows')},same[t])

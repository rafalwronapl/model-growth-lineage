"""Fresh prompt generator for the paper runs (plan L + P, audit E H3/B4): NEW entities and NEW templates only.

Every task has >=3 templates never used in atlas/tasks.py or any atlas run; template 'T2' is the predeclared TRANSFER
template (kept out of any DEV-side choice). Block = lexical entity (name / country / object / noun pair), the unit for
DEV/TEST splits and block bootstraps. Entity lists are disjoint from tasks.py (asserted) and from blank_test.CAP.
Tasks: pronoun_so, capital, yesno, blank, sva (lineage L; sva = number agreement with an attractor, for verb writers);
sentiment, reflexive, gender_analogy (scanner P).
Disjointness: sha256 of every text is checked against tasks.generate() and stream_atlas attractor rows (must be 0 hits).
Usage: python -m atlas.paper_gen [seed=11]   -> data/paper_L/<task>.json + manifest.json (hashes, counts, seed)
In code: rows(task) -> list of dict(task,cls,block,template,text,pos,neg); build_rows(atlas,task) adds pos_id,neg_id,ids.
"""
import sys,json,hashlib,random,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas import tasks as T
OUT=ROOT/'data'/'paper_L'
SEED=11
MALE2=['Oliver','William','Charles','Edward','Arthur','Patrick','Joseph','Andrew','Simon','Victor','Walter','Philip','Martin','Nathan','Oscar','Leo','Hugo','Felix','Isaac','Raymond']
FEMALE2=['Olivia','Charlotte','Victoria','Margaret','Eleanor','Hannah','Isabella','Natalie','Claire','Diana','Fiona','Irene','Judith','Lillian','Miriam','Nora','Rebecca','Stella','Vera','Wendy']
CAPITALS2=[('Finland','Helsinki'),('Denmark','Copenhagen'),('Belgium','Brussels'),('the Netherlands','Amsterdam'),('Australia','Canberra'),('Iraq','Baghdad'),('Syria','Damascus'),
 ('Bulgaria','Sofia'),('Scotland','Edinburgh'),('Wales','Cardiff'),('Indonesia','Jakarta'),('the Philippines','Manila'),('Pakistan','Islamabad'),('Afghanistan','Kabul'),('South Korea','Seoul'),
 ('Taiwan','Taipei'),('Tunisia','Tunis'),('Saudi Arabia','Riyadh'),('the Czech Republic','Prague'),('Switzerland','Bern'),('Jamaica','Kingston')]
OBJ2=['kettle','ladder','mirror','stool','basket','pillow','helmet','drawer','candle','wallet','blanket','jar','crate','tent','rope','shelf','vase','trunk']
NOUNS2=[('florist','florists'),('mechanic','mechanics'),('sculptor','sculptors'),('violinist','violinists'),('chemist','chemists'),('cashier','cashiers'),('butcher','butchers'),('referee','referees'),('senator','senators'),('architect','architects'),('dentist','dentists'),('lifeguard','lifeguards'),('novelist','novelists'),('pianist','pianists'),('shepherd','shepherds'),('weaver','weavers')]
PLACES2=[('barn','barns'),('canal','canals'),('chapel','chapels'),('pier','piers'),('mill','mills'),('vineyard','vineyards'),('harbor','harbors'),('tunnel','tunnels')]
PAIRS2=[('sharp','dull'),('warm','cool'),('bright','dim'),('smooth','rough'),('tight','loose'),('sweet','sour'),('fresh','stale'),('round','square'),('cheap','expensive'),('narrow','wide'),('shiny','rusty'),('solid','hollow'),('straight','crooked'),('plain','fancy')]
THINGS2=['restaurant','museum','flight','lecture','podcast','festival','workshop','exhibit','novel','album']
POS_ADJ2=['superb','marvelous','outstanding','splendid','enjoyable','impressive','charming','remarkable'];NEG_ADJ2=['dull','mediocre','frustrating','unpleasant','tedious','miserable','lousy','disastrous']
GENDER2=[('hero','heroine'),('wizard','witch'),('bull','cow'),('grandson','granddaughter'),('boyfriend','girlfriend'),('god','goddess'),('master','mistress'),('lion','lioness'),('tiger','tigress'),('dad','mom'),('papa','mama'),('lad','lass'),('sir','madam'),('emperor','empress'),('duke','duchess'),('widower','widow'),('landlord','landlady'),('steward','stewardess')]
ADV=['quietly','suddenly','finally','almost','nearly','simply','gladly','secretly','openly','proudly']
TPL={
 'pronoun_so':['{n} missed the {v} this morning, so','After the long {e}, {n} felt {s}, so','When the rain started, {n} had no umbrella, so'],
 'capital':['Geography quiz. Country: {c}. Capital city:','Everyone knows that the capital city of {c} is','Q: Which city is the capital of {c}?\nA:','{c} has its seat of government in its capital,'],
 'blank':['Fill in the blank: the capital of {c} is ____.\nAnswer:','Complete the sentence: ____ is the capital of {c}.\nThe missing word is:','Worksheet. {c} - capital: ____\nAnswer:'],
 'sva':['Last winter the {s} inside the {pp}','By noon the {s} from the {pp}','Earlier today the {s} across from the {pp}'],
 'yesno':['Fact: the {o} is {x}.\nIs the {o} {q}? Answer:','{n} says that the {o} is {x}.\nQ: Is the {o} {q}?\nA:','Note: the {o} is {x}. Question: is the {o} {q}? Reply Yes or No:'],
 'sentiment':['The {t} turned out to be {a}. All in all, the experience was','My friend said the {t} was {a}, and I agree. Overall it was','Review of the {t}: {a}. Verdict:'],
 'reflexive':['{n} {adv} blamed','{n} {adv} bought a gift for','In the mirror, {n} {adv} saw'],
 'gender_analogy':['{m2} : {f2} :: {m} :','If {m2} becomes {f2}, then {m} becomes','The female counterpart of {m2} is {f2}; the female counterpart of {m} is']}
V=['bus','train','tram','ferry','flight'];E=['meeting','hike','exam','rehearsal','shift'];S=['hungry','sleepy','dizzy','relieved','restless']
def _r(task,cls,block,tpl,text,pos,neg):return dict(task=task,cls=cls,block=block,template=f'T{tpl}',text=text,pos=pos,neg=neg)
def rows(task,seed=SEED,per_class=None):
    rng=random.Random(f'{seed}|{task}');o=[];tp=TPL[task]
    if task=='pronoun_so':
        for names,cls,p,n in ((MALE2,'male',' he',' she'),(FEMALE2,'female',' she',' he')):
            for nm,i in itertools.product(names,range(len(tp))):
                for v,e,s in zip(rng.sample(V,4),rng.sample(E,4),rng.sample(S,4)):o.append(_r(task,cls,nm,i,tp[i].format(n=nm,v=v,e=e,s=s),p,n))
    elif task=='capital':
        for (c,cap),i in itertools.product(CAPITALS2,range(len(tp))):
            for c2,cap2 in rng.sample([x for x in CAPITALS2 if x[1]!=cap],3):o.append(_r(task,'capital',c,i,tp[i].format(c=c),' '+cap,' '+cap2))
    elif task=='blank':
        for (c,cap),i in itertools.product(CAPITALS2,range(len(tp))):
            for c2,cap2 in rng.sample([x for x in CAPITALS2 if x[1]!=cap],4):o.append(_r(task,'blank',c,i,tp[i].format(c=c),' '+cap,' '+cap2))
    elif task=='sva':
        for (sg,pl),i in itertools.product(NOUNS2,range(len(tp))):
            for a,ap in rng.sample(PLACES2,5):o+=[_r(task,'sg',sg,i,tp[i].format(s=sg,pp=ap),' was',' were'),_r(task,'pl',sg,i,tp[i].format(s=pl,pp=a),' were',' was')]
    elif task=='yesno':
        for ob,(x,y),i in itertools.product(OBJ2,PAIRS2,range(len(tp))):
            nm=rng.choice(MALE2+FEMALE2)
            for st,q,cls in ((x,x,'yes'),(x,y,'no'),(y,y,'yes'),(y,x,'no')):
                if rng.random()<0.5:o.append(_r(task,cls,ob,i,tp[i].format(o=ob,x=st,q=q,n=nm),' Yes' if cls=='yes' else ' No',' No' if cls=='yes' else ' Yes'))
    elif task=='sentiment':
        for t,i in itertools.product(THINGS2,range(len(tp))):
            for pa,na in zip(POS_ADJ2,NEG_ADJ2):o+=[_r(task,'pos',t,i,tp[i].format(t=t,a=pa),' good',' bad'),_r(task,'neg',t,i,tp[i].format(t=t,a=na),' bad',' good')]
    elif task=='reflexive':
        for names,cls,p,n in ((MALE2,'male',' himself',' herself'),(FEMALE2,'female',' herself',' himself')):
            for nm,i in itertools.product(names,range(len(tp))):
                for adv in rng.sample(ADV,4):o.append(_r(task,cls,nm,i,tp[i].format(n=nm,adv=adv).replace('  ',' '),p,n))
    elif task=='gender_analogy':
        for (m,f),i in itertools.product(GENDER2,range(len(tp))):
            for m2,f2 in rng.sample([x for x in GENDER2 if x[0]!=m],6):o.append(_r(task,'female',m,i,tp[i].format(m=m,f=f,m2=m2,f2=f2),' '+f,' '+m))
    if per_class:
        by={}
        for r in o:by.setdefault(r['cls'],[]).append(r)
        o=[r for v in by.values() for r in rng.sample(v,min(per_class,len(v)))]
    return o
def build_rows(atlas,task,seed=SEED,per_class=None):
    """Rows with token ids for this model (single-token pos/neg only), as tasks.build() does."""
    out=[]
    for r in rows(task,seed,per_class):
        p=atlas.token_id(r['pos']);n=atlas.token_id(r['neg'])
        if p is None or n is None or p==n:continue
        out.append(dict(r,pos_id=p,neg_id=n,ids=atlas.ids([r['text']])[0]))
    return out
def h(s):return hashlib.sha256(s.encode()).hexdigest()
def old_texts():
    s={e['text'] for e in T.generate()}
    from atlas.stream_atlas import N2,P2
    for (a,ap),(b,bp) in itertools.product(N2,P2):s|={f'The {a} beside the {bp}',f'The {ap} beside the {b}',f'The {a} beside the {b}',f'The {ap} beside the {bp}'}
    return s
def check_entities():
    from atlas.blank_test import CAP
    from atlas.stream_atlas import N2,P2
    old=dict(names=set(T.MALE+T.FEMALE),countries={c for c,_ in T.CAPITALS}|{c for c,_ in CAP},cities={c for _,c in T.CAPITALS}|{c for _,c in CAP},obj=set(T.OBJ)|{o for o,_ in T.OBJ_PL}|{w for p in P2 for w in p},
             adj={w for p in T.PAIRS+T.ANT for w in p},things=set(T.THINGS),nouns={w for p in T.NOUNS+N2 for w in p},places={w for p in T.PLACES+P2 for w in p},sent_adj=set(T.POS_ADJ+T.NEG_ADJ),gender={w for p in T.GENDER_NOUNS for w in p})
    new=dict(names=set(MALE2+FEMALE2),countries={c.replace('the ','') for c,_ in CAPITALS2},cities={c for _,c in CAPITALS2},obj=set(OBJ2),adj={w for p in PAIRS2 for w in p},things=set(THINGS2),nouns={w for p in NOUNS2 for w in p},places={w for p in PLACES2 for w in p},sent_adj=set(POS_ADJ2+NEG_ADJ2),gender={w for p in GENDER2 for w in p})
    bad={k:sorted(old[k]&new[k]) for k in new if old[k]&new[k]}
    assert not bad,bad
    old_tpl={e['text'] for e in T.generate()}
    return {k:len(v) for k,v in new.items()}
def main(seed=str(SEED)):
    seed=int(seed);OUT.mkdir(parents=True,exist_ok=True);old={h(t) for t in old_texts()};ent=check_entities()
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    sh=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/'Qwen2.5-0.5B'));man=dict(seed=seed,generator_sha256=h(Path(__file__).read_text(encoding='utf-8')),entities=ent,tasks={})
    for task in TPL:
        R=rows(task,seed);hs=[h(r['text']) for r in R];ov=sum(x in old for x in hs);assert ov==0,(task,ov)
        ok=[r for r in build_rows(sh,task,seed)];by={};byt={}
        for r in ok:by[r['cls']]=by.get(r['cls'],0)+1;byt[r['template']]=byt.get(r['template'],0)+1
        json.dump(R,open(OUT/f'{task}.json','w'),indent=0)
        man['tasks'][task]=dict(n=len(R),n_qwen_single_token=len(ok),per_class_qwen=by,per_template_qwen=byt,blocks=len({r['block'] for r in R}),templates=TPL[task],overlap_with_tasks_py=ov,texts_sha256=h(''.join(sorted(hs))))
        print(task,len(R),'rows',by,'blocks',man['tasks'][task]['blocks'],'overlap',ov,flush=True)
    json.dump(man,open(OUT/'manifest.json','w'),indent=1)
if __name__=='__main__':main(*sys.argv[1:])

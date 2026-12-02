"""Analiza testu prospektywnego (PREREG.md w tym katalogu), v2 po recenzji Fable (REVIEW_FABLE.md). Tylko CPU, bez modeli.
Wejścia (na parę i ramię; schemat w PREREG.md §6):
  pred_<pair>_<arm>.json  — ZAMROŻONE przed pierwszym przebiegiem dziecka: units[] z rodzica + sloty dziecka
  child_<pair>_<arm>.json — pomiary dziecka: measured{'task|LxNy': rec}, atlas_C['task|LxNy'] (tylko ramię N), random[rec]
Użycie: python analyze.py <pair> <arm>    |   python analyze.py --selftest   |   python analyze.py --power
Reguły progów są tu stałymi; zmiana po wyniku = nowy test."""
import sys,json,math,random,hashlib
from pathlib import Path
D=Path(__file__).parent
TH=0.25;MULT=10
# ---------------------------------------------------------------- confirmed() z atlas/stream_atlas.py w.196–201 (kopia logiczna)
def confirmed(rec):
    e=rec['effect'];c=rec['ctrl_max'];bc=rec.get('by_class') or {}
    g=abs(e)>=TH and abs(e)>=MULT*c and rec.get('sign_agree',0)>=0.8
    k=bool(bc) and max(abs(v) for v in bc.values())>=max(TH,MULT*c)
    return bool(g or k)
def eval_sign(parent,rec):
    """Znak w klasie oceny rodzica (eval_cls; gdy None — efekt ogólny). Zwraca True/False/None (brak klasy u dziecka)."""
    k=parent.get('eval_cls')
    pv=parent['by_class'].get(k) if k else parent['eff']
    cv=(rec.get('by_class') or {}).get(k) if k else rec['effect']
    if pv is None or cv is None or pv==0:return None
    return (pv>0)==(cv>0)
# ---------------------------------------------------------------- statystyka
def cp(k,n,a=0.05):
    """Clopper–Pearson przez bisekcję na rozkładzie dwumianowym (bez scipy)."""
    if n==0:return (0.0,1.0)
    def cdf(x,p):return sum(math.comb(n,i)*p**i*(1-p)**(n-i) for i in range(0,x+1))
    def bis(f,lo=0.0,hi=1.0):
        for _ in range(60):
            m=(lo+hi)/2
            if f(m):lo=m
            else:hi=m
        return (lo+hi)/2
    lo=0.0 if k==0 else bis(lambda p:1-cdf(k-1,p)<a/2)
    hi=1.0 if k==n else bis(lambda p:cdf(k,p)>a/2)
    return (lo,hi)
def rank(v):
    o=sorted(range(len(v)),key=lambda i:v[i]);r=[0.0]*len(v);i=0
    while i<len(o):
        j=i
        while j+1<len(o) and v[o[j+1]]==v[o[i]]:j+=1
        for t in range(i,j+1):r[o[t]]=(i+j)/2+1
        i=j+1
    return r
def spearman(x,y):
    if len(x)<3:return None
    rx,ry=rank(x),rank(y);mx,my=sum(rx)/len(rx),sum(ry)/len(ry)
    num=sum((a-mx)*(b-my) for a,b in zip(rx,ry));den=math.sqrt(sum((a-mx)**2 for a in rx)*sum((b-my)**2 for b in ry))
    return num/den if den else None
def boot_spearman(x,y,B=2000,seed=0):
    rng=random.Random(seed);n=len(x);vs=[]
    for _ in range(B):
        ix=[rng.randrange(n) for _ in range(n)];s=spearman([x[i] for i in ix],[y[i] for i in ix])
        if s is not None:vs.append(s)
    vs.sort();return (vs[int(0.025*len(vs))],vs[int(0.975*len(vs))-1]) if vs else (None,None)
def mw_greater(a,b):
    """Jednostronny Mann–Whitney H1: a > b; przybliżenie normalne z poprawką na remisy; p."""
    n1,n2=len(a),len(b)
    if n1<2 or n2<2:return None
    r=rank(a+b);U=sum(r[:n1])-n1*(n1+1)/2;mu=n1*n2/2
    N=n1+n2;ties={}
    for v in a+b:ties[v]=ties.get(v,0)+1
    sd=math.sqrt(n1*n2/12*((N+1)-sum(t**3-t for t in ties.values())/(N*(N-1))))
    if sd==0:return None
    z=(U-mu-0.5)/sd;return 0.5*math.erfc(z/math.sqrt(2))
def fisher_greater(a,b,c,d):
    """P(X>=a) hipergeometryczny dla tablicy [[a,b],[c,d]] (H1: odsetek wiersza 1 > wiersza 2)."""
    r1,c1,N=a+b,a+c,a+b+c+d
    def pmf(x):return math.comb(c1,x)*math.comb(N-c1,r1-x)/math.comb(N,r1)
    return sum(pmf(x) for x in range(a,min(r1,c1)+1))
def kappa(pairs):
    n=len(pairs)
    if n==0:return None
    po=sum(a==b for a,b in pairs)/n;pa=sum(a for a,_ in pairs)/n;pb=sum(b for _,b in pairs)/n
    pe=pa*pb+(1-pa)*(1-pb)
    return None if pe==1 else (po-pe)/(1-pe)
def confirmed2(rec,task=None):return confirmed(rec)
# ---------------------------------------------------------------- analiza (v2: poprawki recenzji Fable H4–H7, M4–M9, L6, L7)
def confirmed_robust(rec,cls_rows):
    """Reguła wtórna (H8): gałąź klasowa tylko dla klas z >=2 blokami i >=8 wierszami TEST (cls_rows: klasa -> (n_blocks, n_rows))."""
    e=rec['effect'];c=rec['ctrl_max'];bc={k:v for k,v in (rec.get('by_class') or {}).items() if cls_rows.get(k,(0,0))[0]>=2 and cls_rows.get(k,(0,0))[1]>=8}
    g=abs(e)>=TH and abs(e)>=MULT*c and rec.get('sign_agree',0)>=0.8
    return bool(g or (bc and max(abs(v) for v in bc.values())>=max(TH,MULT*c)))
def confirmed_th(rec,th):
    e=rec['effect'];c=rec['ctrl_max'];bc=rec.get('by_class') or {}
    return bool((abs(e)>=th and abs(e)>=MULT*c and rec.get('sign_agree',0)>=0.8) or (bc and max(abs(v) for v in bc.values())>=max(th,MULT*c)))
REDUCED_TASKS=['sva_that','animal_sound','add1','copy_seq']   # = tasks_new.REDUCED (selftest sprawdza)
def units_sha(units):return hashlib.sha256(json.dumps(units,sort_keys=True,ensure_ascii=False).encode()).hexdigest()   # N3: kanon §6
REQ_U=('task','parent_neuron','stratum','eff','eff_main','by_class','eval_cls','parent_ctrl_max','parent_noise','parent_confirmed',
       'has_twin','dup_layer','previously_measured','near_far','rank_band','child_slots','parent_confirmed_robust')
def validate(pred,child,frozen_sha=None):
    """L6: schemat + sha prognoz; H7: kompletność — każdy slot z pred musi mieć pomiar (inaczej INCOMPLETE)."""
    for u in pred['units']:
        miss=[k for k in REQ_U if k not in u];assert not miss,('pred unit bez pól',miss,u.get('parent_neuron'))
    if frozen_sha is not None:assert units_sha(pred['units'])==frozen_sha,('sha(units) != FROZEN_pred',units_sha(pred['units']),frozen_sha)
    M=child['measured'];need=[f"{u['task']}|{s['neuron']}" for u in pred['units'] for s in u['child_slots']]
    joint=[f"{u['task']}|joint|{u['parent_neuron']}" for u in pred['units'] if u['dup_layer']]
    return sorted(k for k in need+joint if k not in M)
def h_n1(units,M,C,slots,rule,pkey='parent_confirmed'):
    def key(u,s):return f"{u['task']}|{s['neuron']}"
    P={key(u,s) for u in units if u['stratum']=='A' and u[pkey] for s in u['child_slots'] if s['slot'] in slots}
    inter=P&C;prec_k=sum(rule(M[p],p.split('|')[0]) for p in P)
    sg=[];sgc=[]
    for u in units:
        if u['stratum']=='A' and u[pkey]:
            for s in u['child_slots']:
                if key(u,s) in P:
                    x=eval_sign(u,M[key(u,s)])
                    if x is not None:
                        sg.append(x)
                        if rule(M[key(u,s)],u['task']):sgc.append(x)
    rec=len(inter)/len(C) if C else None;prec=prec_k/len(P) if P else None;sgn=sum(sg)/len(sg) if sg else None
    if len(C)<8:v='UNDETERMINED'
    elif rec<0.5 or (sgn is not None and sgn<0.9) or (prec is not None and prec<0.3):v='NOT_REPRODUCED'   # H7: prec<0,3 domknięte
    elif rec>=0.8 and prec is not None and prec>=0.6 and sgn is not None and sgn>=0.9:v='TRANSFER_REPRODUCES_SCREEN'
    else:v='PARTIAL'
    return dict(nP=len(P),nC=len(C),nPC=len(inter),recall=rec,recall_ci=cp(len(inter),len(C)),precision=prec,precision_ci=cp(prec_k,len(P)),
                sign=sgn,sign_ci=cp(sum(sg),len(sg)),n_sign=len(sg),sign_on_child_confirmed=(sum(sgc)/len(sgc) if sgc else None),n_sign_cc=len(sgc),verdict=v)
def lineage(units,M,rule=confirmed):
    def key(u,s):return f"{u['task']}|{s['neuron']}"
    # jedna wartość na (zadanie, neuron rodzica): kopia old o większym |efekcie w eval_cls| (M8); status = którakolwiek kopia (M7)
    rows=[]
    for u in units:
        olds=[s for s in u['child_slots'] if s['slot']=='old']
        recs=[M[key(u,s)] for s in olds];best=max(recs,key=lambda r:abs(main_eff(u,r)))
        rows.append(dict(u=u,best=best,c_any=any(rule(r) for r in recs),c0=rule(recs[0]),e_c=main_eff(u,best),
                         joint=M.get(f"{u['task']}|joint|{u['parent_neuron']}"),recs=recs))
    pos=[r for r in rows if r['u']['parent_confirmed']]
    # L1 znak (jedna wartość na neuron rodzica)
    sg=[eval_sign(r['u'],r['best']) for r in pos];sg=[x for x in sg if x is not None]
    L1=dict(n=len(sg),agree=sum(sg),rate=sum(sg)/len(sg) if sg else None,ci=cp(sum(sg),len(sg)))
    L1['verdict']='UNDETERMINED' if len(sg)<10 else ('SUPPORTED' if L1['rate']>=0.9 else 'NOT_SUPPORTED')
    # L2 (M7): PPV + odsetek nowych potwierdzeń u dziecka wśród niepotwierdzonych rodzica w paśmie R1
    ppv_k=sum(r['c_any'] for r in pos);r1=[r for r in rows if not r['u']['parent_confirmed'] and r['u']['rank_band']=='R1']
    nk=sum(r['c_any'] for r in r1)
    L2=dict(n_parent_pos=len(pos),ppv=ppv_k/len(pos) if pos else None,ppv_ci=cp(ppv_k,len(pos)),ppv_copy0=(sum(r['c0'] for r in pos)/len(pos) if pos else None),
            n_R1_neg=len(r1),new_in_child_R1=nk/len(r1) if r1 else None,new_ci=cp(nk,len(r1)))
    L2['verdict']=('UNDETERMINED' if len(pos)<8 else 'SUPPORTED' if L2['ppv']>=0.6 and L2['ppv_ci'][0]>0.3 else 'NOT_SUPPORTED')
    # L3 (H4, H5): stopniowanie |e| w obrębie zadania, jednostki ponad szumem (próg tą samą statystyką co eff_main: parent_noise),
    # tylko zgodny znak; statystyka = średnia ważona (n) Spearmana per zadanie; bootstrap klastrowy po neuronach rodzica
    abv=[r for r in rows if abs(r['u']['eff_main'])>=3*r['u']['parent_noise'] and eval_sign(r['u'],r['best'])]
    def stat(rs):
        by={};num=0;den=0
        for r in rs:by.setdefault(r['u']['task'],[]).append(r)
        for t,v in by.items():
            if len(v)<4:continue
            s=spearman([abs(r['u']['eff_main']) for r in v],[abs(r['e_c']) for r in v])
            if s is not None:num+=s*len(v);den+=len(v)
        return num/den if den else None
    rho=stat(abv);ci=(None,None)
    if rho is not None:
        cl={};rng=random.Random(0);vs=[]
        for r in abv:cl.setdefault(r['u']['parent_neuron'],[]).append(r)
        ks=list(cl)
        for _ in range(2000):
            smp=[x for k in (rng.choice(ks) for _ in ks) for x in cl[k]];v=stat(smp)
            if v is not None:vs.append(v)
        vs.sort();ci=(vs[int(0.025*len(vs))],vs[int(0.975*len(vs))-1]) if vs else (None,None)
    n_eff=sum(len([r for r in abv if r['u']['task']==t]) for t in {r['u']['task'] for r in abv} if len([r for r in abv if r['u']['task']==t])>=4)
    L3=dict(n=len(abv),n_in_tasks_ge4=n_eff,rho_within_task=rho,ci=ci)
    L3['verdict']=('UNDETERMINED' if n_eff<20 or rho is None else 'SUPPORTED' if ci[0]>0.3 else
                   'NOT_SUPPORTED' if ci[1]<0.5 or rho<0.3 else 'INCONCLUSIVE')
    def ratio(u,e):return e/u['eff_main'] if u['eff_main'] else None
    base=[r for r in rows if abs(r['u']['eff_main'])>=3*r['u']['parent_noise'] and abs(r['u']['eff_main'])>=0.1]
    # L4 (M9, EKSPLORACYJNE): tylko warstwy pojedyncze; bez bliźniaka > z bliźniakiem; >=10/grupę, p<0,05
    sing=[r for r in base if not r['u']['dup_layer']]
    tw=[ratio(r['u'],r['e_c']) for r in sing if r['u']['has_twin']];nt=[ratio(r['u'],r['e_c']) for r in sing if not r['u']['has_twin']]
    p4=mw_greater(nt,tw);L4=dict(exploratory=True,n_twin=len(tw),n_notwin=len(nt),median_twin=med(tw),median_notwin=med(nt),p=p4)
    L4['verdict']=('UNDETERMINED' if p4 is None or len(tw)<10 or len(nt)<10 else 'SUPPORTED' if p4<0.05 else
                   'NOT_SUPPORTED' if med(nt)<=med(tw) else 'INCONCLUSIVE')
    # L5 (H6, EKSPLORACYJNE): w obrębie jednostki — łączna ablacja obu kopii vs pojedyncza kopia (|ratio|), test znaków jednostronny
    dd=[r for r in base if r['u']['dup_layer'] and r['joint'] is not None]
    diffs=[abs(main_eff(r['u'],r['joint']))-max(abs(main_eff(r['u'],x)) for x in r['recs']) for r in dd]
    npos=sum(d>0 for d in diffs);nz=sum(d!=0 for d in diffs)
    p5=sum(math.comb(nz,i) for i in range(npos,nz+1))/2**nz if nz else None
    L5=dict(exploratory=True,n=len(dd),n_joint_gt_single=npos,p_sign=p5,median_diff=med(diffs),
            between_groups_descr=dict(median_single=med([ratio(r['u'],r['e_c']) for r in sing]),
                                     median_dup_mean_copy=med([ratio(r['u'],sum(main_eff(r['u'],x) for x in r['recs'])/len(r['recs'])) for r in base if r['u']['dup_layer']])))
    L5['verdict']=('UNDETERMINED' if p5 is None or nz<10 else 'SUPPORTED' if p5<0.05 else 'NOT_SUPPORTED' if npos<=nz/2 else 'INCONCLUSIVE')
    return dict(L1=L1,L2=L2,L3=L3,L4=L4,L5=L5)
def analyze(pred,child,frozen_sha=None,cls_rows=None):
    ts=child.get('task_set','FULL');assert ts in ('FULL','REDUCED'),ts
    if frozen_sha is not None:assert units_sha(pred['units'])==frozen_sha,('sha(units) != FROZEN_pred',units_sha(pred['units']),frozen_sha)
    if ts=='REDUCED':   # N1: wariant awaryjny — zawężenie units i C do REDUCED_TASKS przed walidacją kompletności
        keep=set(REDUCED_TASKS);pred=dict(pred,units=[u for u in pred['units'] if u['task'] in keep])
        child=dict(child,atlas_C=[c for c in child.get('atlas_C',[]) if c.split('|')[0] in keep],
                   atlas_C_robust=[c for c in child.get('atlas_C_robust',[]) if c.split('|')[0] in keep])
    missing=validate(pred,child,None)
    out=dict(pair=pred['pair'],arm=pred['arm'],task_set=ts,prediction_sha256=units_sha(pred['units']),missing=missing)
    if missing:out['main_verdict']='INCOMPLETE';return out
    M=child['measured'];units=pred['units'];arm=pred['arm']
    if arm=='N':
        C=set(child['atlas_C'])
        out['H_N1']=dict(a=h_n1(units,M,C,('old',),confirmed2),b=h_n1(units,M,C,('old','twin'),confirmed2))
        out['main_verdict']=out['H_N1']['a']['verdict']
        # podzbiory i czułości (M5); C zawężane do zadań podzbioru
        sub={}
        for nm,f in (('NEAR',lambda u:u['near_far']=='NEAR'),('FAR',lambda u:u['near_far']=='FAR'),('never_measured',lambda u:not u['previously_measured'])):
            us=[u for u in units if f(u)];ts={u['task'] for u in us}
            sub[nm]=h_n1(us,M,{c for c in C if c.split('|')[0] in ts},('old',),confirmed2)
        out['subsets']=sub
        if cls_rows is not None:   # N2: reguła odporna dla P (parent_confirmed_robust) i C (atlas_C_robust wymagane)
            assert 'atlas_C_robust' in child,'brak atlas_C_robust'
            out['H_N1_robust']=h_n1(units,M,set(child['atlas_C_robust']),('old',),lambda r,t:confirmed_robust(r,cls_rows.get(t,{})),pkey='parent_confirmed_robust')
        out['threshold_stability']={str(th):h_n1(units,M,C,('old',),lambda r,t,th=th:confirmed_th(r,th))['precision'] for th in (0.25,0.35,0.45,0.55)}
        rnd=child.get('random',[])   # tło: ctrl_max LOO (bez samego siebie) jako wariant główny
        rk=sum(confirmed(dict(r,ctrl_max=max([abs(x['effect']) for j,x in enumerate(rnd) if j!=i and x.get('task')==r.get('task')] or [0.0]))) for i,r in enumerate(rnd))
        pk=[confirmed(M[f"{u['task']}|{s['neuron']}"]) for u in units if u['stratum']=='A' and u['parent_confirmed'] for s in u['child_slots'] if s['slot']=='old']
        fp=fisher_greater(sum(pk),len(pk)-sum(pk),rk,len(rnd)-rk) if pk and rnd else None
        out['H_N2']=dict(random_confirmed=rk,n_random=len(rnd),random_ci=cp(rk,len(rnd)),fisher_p=fp,
                         verdict='UNDETERMINED' if fp is None else 'SUPPORTED' if fp<0.01 else 'NOT_SUPPORTED')
        out['baseline']=child.get('baseline')   # M10: margines/trafność per zadanie i model (raport, nie filtr)
    out['LINEAGE']=lineage(units,M)
    pt={}
    for u in units:
        s0=[s for s in u['child_slots'] if s['slot']=='old'];c=any(confirmed(M[f"{u['task']}|{s['neuron']}"]) for s in s0)
        d=pt.setdefault(u['task'],dict(n=0,parent_pos=0,child_pos=0,both=0));d['n']+=1;d['parent_pos']+=u['parent_confirmed'];d['child_pos']+=c;d['both']+=bool(u['parent_confirmed'] and c)
    out['per_task']=pt
    if arm=='R':
        L=out['LINEAGE'];out['H_R1']=dict(ppv=L['L2']['ppv'],ci=L['L2']['ppv_ci'],n=L['L2']['n_parent_pos'],
                                          verdict='UNDETERMINED' if L['L2']['n_parent_pos']<5 else ('SUPPORTED' if L['L2']['ppv']>=0.6 else 'NOT_SUPPORTED'))
        out['H_R2']=L['L1']
    return out
def med(v):
    v=sorted(x for x in v if x is not None)
    return None if not v else (v[len(v)//2] if len(v)%2 else (v[len(v)//2-1]+v[len(v)//2])/2)
def main_eff(u,rec):
    k=u.get('eval_cls')
    if not k:return rec['effect']
    bc=rec.get('by_class') or {};assert k in bc,('brak eval_cls u dziecka',k);return bc[k]
# ---------------------------------------------------------------- moc (dwumian/symulacja; PREREG §8)
def power(seed=1,B=4000):
    rng=random.Random(seed);rep={}
    for nC in (6,8,12,16,24):
        for tr in (0.7,0.8,0.9,0.95):
            ok=sum(sum(rng.random()<tr for _ in range(nC))/nC>=0.8 for _ in range(B))/B
            rep[f'recall>=0.8|C={nC},true={tr}']=round(ok,3)
    for n in (24,48,96,192):
        for rho in (0.3,0.5,0.7):
            hit=0
            for _ in range(100):
                xs=[rng.gauss(0,1) for _ in range(n)];ys=[rho*a+math.sqrt(1-rho*rho)*rng.gauss(0,1) for a in xs]
                lo,_=boot_spearman(xs,ys,B=200,seed=rng.randrange(10**9));hit+=lo is not None and lo>0.3
            rep[f'L3 lowCI>0.3|n={n},rho={rho}']=round(hit/100,3)
    for n in (5,10,20):
        hit=0
        for _ in range(1000):
            a=[rng.gauss(1.0,0.5) for _ in range(n)];b=[rng.gauss(0.6,0.5) for _ in range(n)];p=mw_greater(a,b);hit+=p is not None and p<0.10
        rep[f'L4/L5 MW p<0.10|n={n}/grupa,d=0.8']=round(hit/1000,3)
    return rep
# ---------------------------------------------------------------- selftest (dane syntetyczne; L7: braki, prec<0,3, zadanie bez kontrastu, L3 bez stopniowania)
def synth(mode='transfer',seed=0,n_task=8,per=24,arm='N'):
    """mode: transfer | none | sign_only (znak zachowany, wielkość dziecka niezależna) | lowprec."""
    rng=random.Random(seed);units=[];M={};C=[];rnd=[]
    for t in range(n_task):
        task=f't{t}';nocon=(t%4==3)
        for i in range(per):
            stratum='A' if i<8 else 'S';band='A' if i<8 else ('R1' if i<16 else 'R2');l=rng.randrange(48)
            strong=i<4 or (band=='R1' and rng.random()<0.3)
            pe=rng.choice([-1,1])*rng.uniform(0.3,2.0) if strong else rng.gauss(0,0.02)
            bc={} if nocon else {'x':pe*1.2,'y':pe*0.8};eval_cls=None if nocon else 'x';em=pe if nocon else bc['x']
            pr=dict(effect=pe,by_class=bc,sign_agree=0.9 if abs(pe)>0.25 else 0.5,ctrl_max=0.002)
            dup=16<=l<32;twin=rng.random()<0.5
            slots=[dict(neuron=f'L{l+16 if l>=32 else l}N{i}',slot='old',dup_index=0)]
            if dup:slots.append(dict(neuron=f'L{l+16}N{i}',slot='old',dup_index=1))
            slots.append(dict(neuron=f'L{l}N{i+13824}',slot='twin',dup_index=0))
            u=dict(task=task,parent_neuron=f'L{l}N{i}',stratum=stratum,eff=pe,eff_main=em,by_class=bc,eval_cls=eval_cls,parent_ctrl_max=0.002,
                   parent_noise=0.004,parent_confirmed=confirmed(pr),parent_confirmed_robust=confirmed(pr) and (nocon is False),child_slots=slots,has_twin=twin,dup_layer=dup,
                   previously_measured=rng.random()<0.3,near_far='NEAR' if t<4 else 'FAR',rank_band=band)
            units.append(u);g=abs(rng.gauss(1,0.5))
            for s in slots:
                if mode=='transfer':f=(0.4 if (twin and s['slot']=='old') else 0.8)*(0.6 if dup else 1.0)
                elif mode=='sign_only':f=rng.uniform(0.05,3.0)/abs(pe) if pe else 0.0
                elif mode=='lowprec':f=0.8 if i%5==0 else 0.02
                else:f=rng.uniform(-0.3,0.3)
                ce=pe*f+rng.gauss(0,0.01);cb={} if nocon else {'x':bc['x']*f+rng.gauss(0,0.01),'y':bc['y']*f}
                M[f'{task}|{s["neuron"]}']=dict(effect=ce,by_class=cb,sign_agree=0.9 if abs(ce)>0.25 else 0.5,ctrl_max=0.002)
            if dup:
                je=pe*(0.9 if mode=='transfer' else rng.uniform(-0.3,0.3));jb={} if nocon else {'x':je*1.2,'y':je*0.8}
                M[f'{task}|joint|{u["parent_neuron"]}']=dict(effect=je,by_class=jb,sign_agree=0.9,ctrl_max=0.002)
        for u in units:
            if u['task']==task and u['stratum']=='A':
                k=f"{task}|{u['child_slots'][0]['neuron']}"
                if confirmed(M[k]) and mode in('transfer','lowprec'):C.append(k)
        if t==0:C.append(f'{task}|L60N99999')
        M[f'{task}|L60N99999']=dict(effect=0.5,by_class={},sign_agree=0.9,ctrl_max=0.002)
        for j in range(10):rnd.append(dict(effect=rng.gauss(0,0.003),by_class={'x':rng.gauss(0,0.003)},sign_agree=0.5,ctrl_max=0.002))
    return dict(pair='SYN',arm=arm,units=units,sha256=units_sha(units)),dict(measured=M,atlas_C=C,atlas_C_robust=[c for c in C if int(c.split('|')[0][1:])%4!=3],random=rnd)
def selftest():
    p,c=synth('transfer');r=analyze(p,c,frozen_sha=units_sha(p['units']),cls_rows={f't{i}':{'x':(2,10),'y':(2,10)} for i in range(8)})
    assert r['H_N1_robust']['nP']<r['H_N1']['a']['nP'],('N2: P odporne nie zawężone',r['H_N1_robust'])
    assert r['main_verdict']=='TRANSFER_REPRODUCES_SCREEN',r.get('H_N1')
    assert r['H_N2']['verdict']=='SUPPORTED' and r['H_N2']['random_confirmed']==0
    L=r['LINEAGE'];assert L['L1']['verdict']=='SUPPORTED' and L['L2']['verdict']=='SUPPORTED' and L['L5']['verdict']=='SUPPORTED',L
    assert set(r['subsets'])=={'NEAR','FAR','never_measured'} and '0.55' in r['threshold_stability']
    p,c=synth('none',seed=3);r2=analyze(p,c)
    assert r2['main_verdict'] in ('NOT_REPRODUCED','UNDETERMINED') and r2['LINEAGE']['L1']['verdict']!='SUPPORTED'
    sup=0
    for sd in range(10):   # H4: znak zachowany, brak stopniowania -> L3 nie może dawać SUPPORTED
        p,c=synth('sign_only',seed=10+sd);sup+=analyze(p,c)['LINEAGE']['L3']['verdict']=='SUPPORTED'
    assert sup<=1,('L3 SUPPORTED bez stopniowania',sup)
    p,c=synth('lowprec',seed=5);r5=analyze(p,c);assert r5['H_N1']['a']['precision']<0.3 and r5['main_verdict'] in ('NOT_REPRODUCED','UNDETERMINED'),r5['H_N1']['a']
    p,c=synth('transfer',seed=7);k=next(iter(c['measured']));del c['measured'][k];r6=analyze(p,c);assert r6['main_verdict']=='INCOMPLETE' and r6['missing']
    p,c=synth('transfer',n_task=1,per=10);assert analyze(p,c)['main_verdict']=='UNDETERMINED'      # |C|<8
    p,c=synth('transfer',arm='R');r4=analyze(p,c);assert r4['H_R1']['verdict']=='SUPPORTED'
    p,c=synth('transfer');fz=units_sha(p['units']);p['units'][0]['eff_main']*=-1   # N3: zmiana units przy tym samym polu sha256
    try:analyze(p,c,frozen_sha=fz);raise SystemExit('sha check failed')
    except AssertionError:pass
    p,c=synth('transfer',seed=11)   # N1: REDUCED — pomiary tylko dla 4 zadań, nazwy jak REDUCED_TASKS
    mp={f't{i}':t for i,t in enumerate(REDUCED_TASKS+['x1','x2','x3','x4'])}
    for u in p['units']:u['task']=mp[u['task']]
    M2={};[M2.__setitem__(mp[k.split('|')[0]]+'|'+k.split('|',1)[1],v) for k,v in c['measured'].items()]
    c=dict(c,measured={k:v for k,v in M2.items() if k.split('|')[0] in REDUCED_TASKS},atlas_C=[mp[x.split('|')[0]]+'|'+x.split('|',1)[1] for x in c['atlas_C']],atlas_C_robust=[],task_set='REDUCED')
    rr=analyze(p,c);assert rr['main_verdict']!='INCOMPLETE' and rr['task_set']=='REDUCED',rr.get('missing',[])[:3]
    sys.path.insert(0,str(D));import tasks_new;assert tasks_new.REDUCED==REDUCED_TASKS
    assert abs(cp(0,140)[1]-0.026)<0.002 and abs(cp(13,15)[0]-0.595)<0.01
    assert confirmed(dict(effect=0.1,by_class={'a':0.3},sign_agree=0.5,ctrl_max=0.001)) and not confirmed(dict(effect=0.3,by_class={},sign_agree=0.7,ctrl_max=0.001))
    assert not confirmed_robust(dict(effect=0.1,by_class={'a':0.3},sign_agree=0.5,ctrl_max=0.001),{'a':(1,4)})
    print('SELFTEST OK',json.dumps(dict(syn_true=r['main_verdict'],L_true={k:v['verdict'] for k,v in L.items()},
          syn_false=r2['main_verdict'],L3_sign_only_supported=f'{sup}/10',lowprec=r5['main_verdict'],missing=r6['main_verdict']),ensure_ascii=False))
if __name__=='__main__':
    a=sys.argv[1:]
    if a==['--selftest']:selftest()
    elif a==['--power']:
        rep=power();(D/'power.json').write_text(json.dumps(rep,indent=1),encoding='utf-8');print(json.dumps(rep,indent=1))
    else:
        pair,arm=a;pr=json.loads((D/f'pred_{pair}_{arm}.json').read_text(encoding='utf-8'));ch=json.loads((D/f'child_{pair}_{arm}.json').read_text(encoding='utf-8'))
        fz=json.loads((D/f'FROZEN_pred_{pair}_{arm}.json').read_text(encoding='utf-8'))['sha256']
        cr=json.loads((D/'tasks_new_dry.json').read_text(encoding='utf-8')).get('class_rows',{}) if arm=='N' else None
        r=analyze(pr,ch,frozen_sha=fz,cls_rows=cr);(D/f'result_{pair}_{arm}.json').write_text(json.dumps(r,indent=1,ensure_ascii=False),encoding='utf-8')
        print(json.dumps(r,indent=1,ensure_ascii=False)[:4000])

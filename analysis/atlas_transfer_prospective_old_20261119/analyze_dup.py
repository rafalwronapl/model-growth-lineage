"""Aneks DUP (PREREG_ANEKS_DUP.md §4): analiza neuronów w blokach ZDUPLIKOWANYCH vs PRZESUNIĘTYCH vs NIEZMIENIONYCH.
Nie zmienia analyze.py (zamrożony; główna analiza liczona jak w FROZEN na pred_<pair>_N.json z jednostkami A∪S).
Wejście: pred_main (A∪S), pred_dup (jednostki stratum 'D' z select_dup), child (measured). Reguły/progi = analyze.lineage (L1/L2).
Hipotezy aneksu (osobna rodzina, per para): D-L2 PPV w dup (A∪S∪D z warstw dup) SUPPORTED: PPV>=0,6 i dolna CI>0,3, n>=8;
D-L1 znak >=0,9, n>=10. Opisowo: te same miary dla shifted/unchanged (A∪S), Fisher dwustronny dup vs shifted, PPV kopii 0/1, L5 joint."""
import sys,json,math,importlib.util,random
from pathlib import Path
HERE=Path(__file__).resolve().parent
sp=importlib.util.spec_from_file_location('atlas_prosp_analyze',HERE/'analyze.py');AN=importlib.util.module_from_spec(sp);sys.modules['atlas_prosp_analyze']=AN;sp.loader.exec_module(AN)
def layer(u):return int(u['parent_neuron'][1:].split('N')[0])
def category(pair,l):
    lo,hi=(16,32) if pair=='Qwen2.5' else (8,32)
    return 'unchanged' if l<lo else ('dup' if l<hi else 'shifted')
def fisher2(a,b,c,d):
    n1,n2,k=a+b,c+d,a+c;N=n1+n2
    if N==0 or n1==0 or n2==0:return None
    pm=lambda x:math.comb(n1,x)*math.comb(n2,k-x)/math.comb(N,k)
    p0=pm(a);return min(1.0,sum(pm(x) for x in range(max(0,k-n2),min(k,n1)+1) if pm(x)<=p0*(1+1e-9)))
def analyze_dup(pred_main,pred_dup,child):
    pair=pred_main['pair'];assert pred_dup['pair']==pair and all(u['stratum']=='D' for u in pred_dup['units'])
    assert all(u['dup_layer'] and category(pair,layer(u))=='dup' for u in pred_dup['units']),'jednostka D poza warstwami dup'
    M=child['measured'];ts=child.get('task_set','FULL')
    keep=set(AN.REDUCED_TASKS) if ts=='REDUCED' else None
    U=[u for u in pred_main['units'] if keep is None or u['task'] in keep];D=[u for u in pred_dup['units'] if keep is None or u['task'] in keep]
    miss=[f"{u['task']}|{s['neuron']}" for u in U+D for s in u['child_slots'] if s['slot']=='old' and f"{u['task']}|{s['neuron']}" not in M]
    if miss:return dict(pair=pair,verdict='INCOMPLETE',missing=miss[:20])
    groups=dict(dup=[u for u in U if category(pair,layer(u))=='dup']+D,shifted=[u for u in U if category(pair,layer(u))=='shifted'],
                unchanged=[u for u in U if category(pair,layer(u))=='unchanged'])
    out=dict(pair=pair,task_set=ts,n_units={k:len(v) for k,v in groups.items()},n_D=len(D),groups={})
    for k,v in groups.items():
        if not v:out['groups'][k]=None;continue
        L=AN.lineage(v,M);out['groups'][k]=dict(L1=L['L1'],L2=L['L2'],L5=L['L5'] if k=='dup' else None)
    def pos(k):
        g=out['groups'].get(k)
        if not g or not g['L2']['n_parent_pos']:return (0,0)
        return (round(g['L2']['ppv']*g['L2']['n_parent_pos']),g['L2']['n_parent_pos'])
    (a,n1),(c,n2)=pos('dup'),pos('shifted')
    out['dup_vs_shifted_descr']=dict(ppv_dup=a/n1 if n1 else None,ppv_shifted=c/n2 if n2 else None,fisher2_p=fisher2(a,n1-a,c,n2-c))
    cp0=cp1=n=0   # PPV kopii 0 i kopii 1 osobno (opisowo)
    for u in groups['dup']:
        if not u['parent_confirmed']:continue
        olds=[s for s in u['child_slots'] if s['slot']=='old'];r=[AN.confirmed(M[f"{u['task']}|{s['neuron']}"]) for s in olds]
        n+=1;cp0+=r[0];cp1+=r[1]
    gD=AN.lineage(D,M)['L2'] if D else None   # opisowo (R-Opus): PPV samego stratum D (pasmo 5-256, bez A)
    out['D_only_ppv_descr']=dict(n=gD and gD['n_parent_pos'],ppv=gD and gD['ppv'])
    out['dup_copy_ppv_descr']=dict(n=n,copy0=cp0/n if n else None,copy1=cp1/n if n else None)
    g=out['groups']['dup']
    out['D_L2']=dict(verdict=g['L2']['verdict'] if g else 'UNDETERMINED',ppv=g and g['L2']['ppv'],ci=g and g['L2']['ppv_ci'],n=g and g['L2']['n_parent_pos'])
    out['D_L1']=dict(verdict=g['L1']['verdict'] if g else 'UNDETERMINED',rate=g and g['L1']['rate'],n=g and g['L1']['n'])
    return out
def power():
    """P(D-L2 SUPPORTED) dla prawdziwego PPV p przy n potwierdzonych rodzica (dokładnie, dwumian)."""
    rep={}
    for n in (8,10,12,16,20,30):
        for p in (0.5,0.6,0.7,0.8,0.9):
            rep[f'n={n},p={p}']=round(sum(math.comb(n,k)*p**k*(1-p)**(n-k) for k in range(n+1) if k/n>=0.6 and AN.cp(k,n)[0]>0.3),3)
    return rep
def synth(mode,seed=0,pair='Qwen2.5'):
    rng=random.Random(seed);units=[];dunits=[];M={};L=48 if pair=='Qwen2.5' else 40;off=16 if pair=='Qwen2.5' else 24
    lo,hi=(16,32) if pair=='Qwen2.5' else (8,32)
    def cl(l):return [l] if l<lo else ([l,l+off] if l<hi else [l+off])
    def rec(e):return dict(effect=e,by_class={},sign_agree=0.95 if abs(e)>0.05 else 0.5,ctrl_max=0.01)
    for t in range(8):
        for i in range(30):
            isD=i>=24;l=rng.randrange(lo,hi) if isD else rng.randrange(L)
            pc=rng.random()<0.6;ep=0.5 if pc else 0.001;cat=category(pair,l)
            slots=[dict(neuron=f'L{c}N{i}',slot='old',dup_index=k) for k,c in enumerate(cl(l))]
            u=dict(task=f't{t}',parent_neuron=f'L{l}N{i}',stratum='D' if isD else 'S',rank_band='D',eff=ep,eff_main=ep,by_class={},eval_cls=None,
                   parent_ctrl_max=0.01,parent_noise=0.004,parent_confirmed=pc,parent_confirmed_robust=pc,parent_sign_agree=0.95,child_slots=slots,
                   has_twin=False,dup_layer=cat=='dup',previously_measured=False,near_far='FAR')
            keep=(mode=='all') or (mode=='dup_fails' and cat!='dup')
            for s in slots:M[f"t{t}|{s['neuron']}"]=rec(ep*0.8 if (pc and keep) else 0.0005)
            if cat=='dup':M[f"t{t}|joint|{u['parent_neuron']}"]=rec(ep if (pc and keep) else 0.0005)
            (dunits if isD else units).append(u)
    return dict(pair=pair,arm='N',units=units),dict(pair=pair,arm='Ndup',units=dunits),dict(measured=M,task_set='FULL')
def selftest():
    a=analyze_dup(*synth('all'));assert a['D_L2']['verdict']=='SUPPORTED' and a['D_L1']['verdict']=='SUPPORTED',a['D_L2']
    b=analyze_dup(*synth('dup_fails',1));assert b['D_L2']['verdict']=='NOT_SUPPORTED' and b['groups']['shifted']['L2']['verdict']=='SUPPORTED',b['D_L2']
    assert b['dup_vs_shifted_descr']['fisher2_p']<0.01
    c=analyze_dup(*synth('all',2,'Qwen3'));assert c['D_L2']['verdict']=='SUPPORTED' and c['n_D']==48
    p,d,ch=synth('all',3);k=f"{d['units'][0]['task']}|{d['units'][0]['child_slots'][0]['neuron']}";del ch['measured'][k]
    assert analyze_dup(p,d,ch)['verdict']=='INCOMPLETE'
    p,d,ch=synth('all',4);d['units'][0]['parent_neuron']='L40N0'
    try:analyze_dup(p,d,ch);raise SystemExit('kategoria D nie sprawdzona')
    except AssertionError:pass
    assert a['D_only_ppv_descr']['n']>0
    assert abs(fisher2(8,2,1,9)-0.0055)<0.001
    print('ANALYZE_DUP SELFTEST OK',json.dumps(dict(all=a['D_L2']['verdict'],dup_fails=b['D_L2']['verdict'],n_units=a['n_units'])))
if __name__=='__main__':
    x=sys.argv[1:]
    if x==['--selftest']:selftest()
    elif x==['--power']:print(json.dumps(power(),indent=1))
    elif len(x)==3:print(json.dumps(analyze_dup(*[json.loads(Path(f).read_text(encoding='utf-8')) for f in x]),indent=1,ensure_ascii=False))

import json,math,random,statistics as st,collections as C
random.seed(0)
SRC={'Qwen2.5':'../atlas/heavy_1110/A3/result.json','Qwen3':'../atlas/heavy_1110/A3_qwen3/result.json'}
def partner(i,cells,side,lim):
    ak='a_parent' if side=='p' else 'a_copy'
    best=None
    for j in cells:
        if j['pair']==i['pair'] or j['task']!=i['task'] or j['cls']!=i['cls']: continue
        if abs(j[ak])<0.3 or (j[ak]>0)!=(i[ak]>0): continue
        dl=abs(j['layer']-i['layer'])
        if lim is not None and dl>lim: continue
        key=(dl,abs(math.log(abs(j[ak])/abs(i[ak]))))
        if best is None or key<best[0]: best=(key,j)
    return best[1] if best else None
def boot(rows,key,f):
    by=C.defaultdict(list)
    for r in rows: by[r['pair']].append(r[key])
    ks=sorted(by); out=[]
    for _ in range(10000):
        s=[]; 
        for k in random.choices(ks,k=len(ks)): s+=by[k]
        out.append(f(s))
    out.sort(); return [out[249],out[9749]]
def signp(k,n):
    from math import comb
    t=sum(comb(n,x) for x in range(0,min(k,n-k)+1))/2**n; return min(1.0,2*t)
def run(name,lim,drop_last):
    cells=json.load(open(SRC[name],encoding='utf-8'))['cells']
    inc=[c for c in cells if c['included']]
    if drop_last:
        mx=max(c['layer'] for c in inc); inc=[c for c in inc if c['layer']!=mx]
    rows=[]
    for i in inc:
        mp=partner(i,cells,'p',lim); ch=partner(i,cells,'c',lim)
        r={'pair':i['pair'],'task':i['task'],'cls':i['cls'],'layer':i['layer'],'r_copy':i['r_copy'],'e_own':abs(i['r_parent']-i['r_copy']),
           'mp':mp['pair'] if mp else None,'ch':ch['copy'] if ch else None}
        if mp: r['e_mp']=abs(mp['r_parent']-i['r_copy']); r['d_mp']=r['e_mp']-r['e_own']
        if ch: r['e_ch']=abs(ch['r_copy']-i['r_copy']); r['d_ch']=r['e_ch']-r['e_own']
        rows.append(r)
    res={'pair_model':name,'layer_limit':lim,'drop_last_layer':drop_last,'n_included':len(inc),'median_e_own_all':st.median(r['e_own'] for r in rows)}
    for k in ['mp','ch']:
        sub=[r for r in rows if 'd_'+k in r]
        if not sub: res[k]={'n':0}; continue
        byn=C.defaultdict(list)
        for r in sub: byn[r['pair']].append(r['d_'+k])
        nm=[st.mean(v) for v in byn.values()]; pos=sum(x>0 for x in nm); nz=sum(x!=0 for x in nm)
        res[k]={'n_cells':len(sub),'n_neurons':len(byn),'median_e_own':st.median(r['e_own'] for r in sub),'median_e_base':st.median(r['e_'+k] for r in sub),
                'median_D':st.median(r['d_'+k] for r in sub),'median_D_ci95':boot(sub,'d_'+k,st.median),
                'mean_D':st.mean(r['d_'+k] for r in sub),'mean_D_ci95':boot(sub,'d_'+k,st.mean),
                'cells_D_pos':sum(r['d_'+k]>0 for r in sub),'neurons_D_pos':pos,'neurons_nonzero':nz,'sign_p_two_sided':signp(pos,nz)}
    return res,rows
out={'runs':[]}
for name in SRC:
    for lim in (1,None):
        for dl in (False,True):
            res,rows=run(name,lim,dl); out['runs'].append(res)
            if lim==1 and not dl: out['rows_'+name]=rows
json.dump(out,open('result.json','w',encoding='utf-8'),indent=1,ensure_ascii=False)
for r in out['runs']:
    print(r['pair_model'],'lim',r['layer_limit'],'dropL',r['drop_last_layer'],'n',r['n_included'],'e_own',round(r['median_e_own_all'],3))
    for k in ['mp','ch']:
        x=r[k]
        if x.get('n')==0: print('   ',k,'brak'); continue
        print('   ',k,'n',x['n_cells'],'/',x['n_neurons'],'e_own',round(x['median_e_own'],3),'e_base',round(x['median_e_base'],3),'medD',round(x['median_D'],3),[round(v,3) for v in x['median_D_ci95']],'meanD',round(x['mean_D'],3),[round(v,3) for v in x['mean_D_ci95']],'cells+',x['cells_D_pos'],'neur+',x['neurons_D_pos'],'/',x['neurons_nonzero'],'p',round(x['sign_p_two_sided'],4))

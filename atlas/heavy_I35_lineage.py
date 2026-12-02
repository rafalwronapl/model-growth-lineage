"""TEST I35, krok S0 (tylko wagi, bez forwardów): potwierdzenie mapy głębokości dla pary z heavy_I35_common (domyślnie
'post' = Qwen3.5-9B -> Qwen3.5-27B) z LOKALNYCH safetensors (czytane wiersze/kolumny pojedynczych tensorów, nigdy cały model).

A. skan przekątnej jak atlas.lineage (R=256 pierwszych wierszy gate_proj, d obcięte do min(d_A,d_B)=4096; null = permutacja
   wierszy), co 2. warstwa rodzica przeciw WSZYSTKIM warstwom dziecka -> najlepszy offset (porównywalne z
   analysis/atlas/lineage/Qwen_Qwen3.5-9B-Base__Qwen_Qwen3.5-27B.json, które liczono tak samo zdalnie).
B. sloty mapy (copy_fate, '0-7:0;8-23:0,16,32;24-31:32'): dla KAŻDEJ warstwy rodzica i każdej kopii średni cos gate/up (wiersze)
   i down (kolumny) dla 512 stałych losowych indeksów n<ff_rodzica (ten sam indeks) + null (permutacja indeksów),
   oraz cos bliźniaka szerokości n+12288 (n<5120) w każdej kopii.
C. werdykt heavy_I35_common.check_map: offsety A w mapie i > 3x null, każdy slot B > 3x null, dla pary 'post' przekątna
   >= 0.5x przekątnej pary 9B-Base (§1); typy warstw rodzica i kopii zgodne. MAP_CONFIRMED / MAP_NOT_CONFIRMED (S0 -> stop, decyzja C).
Wynik: analysis/atlas/heavy_1116/I35/lineage_<pair>.json (smoke: I35_smoke/lineage_small.json). Checkpoint po każdej warstwie.
Zasoby: 1 wątek, priorytet Idle; RAM szczytowo ~1 GB (macierz down dziecka bf16 ~0.18 GB + kopia fp32 kolumn) + bufor gate 64x256x4096 fp32 ~0.27 GB.
Czas (szac.): odczyt ~ (32 warstwy x (gate/up 512 wierszy + down) + 3 sloty) ~ 10-30 min z SSD.
Uruchomienie po pobraniu: python -m atlas.heavy_I35_lineage   ;  selftest: --selftest (syntetyczna para, bez prawdziwych wag)
"""
import sys,os,json,time
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from atlas import heavy_I35_common as IC
from atlas.stream_qwen35 import Weights
F=torch.nn.functional
def prefix(W):
    for p in ('model.language_model.','model.'):
        if p+'layers.0.mlp.gate_proj.weight' in W.keys:return p
    raise KeyError('no layer prefix')
def rows(W,k,idx):return W.rows(k,torch.as_tensor(idx))
def cols(W,k,idx):
    if W.sd is not None:return W.sd[k][:,torch.as_tensor(idx)].float()
    with safe_open(str(W.keys[k]),'pt') as h:t=h.get_tensor(k)
    out=t[:,torch.as_tensor(idx)].float();del t;return out
def nlayers(W,p):return 1+max(int(k[len(p)+7:].split('.')[0]) for k in W.keys if k.startswith(p+'layers.'))
def mcos(a,b):return float(F.cosine_similarity(a,b,dim=-1).mean())
def run(Wp,Wc,out_f,ref=None,types=None,R=256,NIDX=512,step=2,log=IC.log):
    pp,pc=prefix(Wp),prefix(Wc);nA,nB=nlayers(Wp,pp),nlayers(Wc,pc)
    ffp=Wp.shape(f'{pp}layers.0.mlp.gate_proj.weight')[0];ffc=Wc.shape(f'{pc}layers.0.mlp.gate_proj.weight')[0]
    dA=Wp.shape(f'{pp}layers.0.mlp.gate_proj.weight')[1];dB=Wc.shape(f'{pc}layers.0.mlp.gate_proj.weight')[1];d=min(dA,dB)
    st=IC.load(out_f.with_suffix('.partial.json')) or dict(layers=[],slots=[])
    sig=dict(nA=nA,nB=nB,ffp=ffp,ffc=ffc,d=d,R=R,NIDX=NIDX,step=step,spec=IC.MAP_SPEC)
    if st.get('sig')!=sig:st=dict(sig=sig,layers=[],slots=[])
    def ck():IC.save(out_f.with_suffix('.partial.json'),st)
    t0=time.time();rng=np.random.default_rng(0);r=min(R,ffp,ffc)
    # ---- A: przekątna
    doneA={x['la'] for x in st['layers']}
    if len(doneA)<len(range(0,nA,step)):
        gB=[F.normalize(rows(Wc,f'{pc}layers.{lb}.mlp.gate_proj.weight',range(r))[:,:d],dim=1) for lb in range(nB)]
        for la in range(0,nA,step):
            perm=torch.from_numpy(np.random.default_rng(1000+la).permutation(r))
            if la in doneA:continue
            An=F.normalize(rows(Wp,f'{pp}layers.{la}.mlp.gate_proj.weight',range(r))[:,:d],dim=1);row=[]
            for lb in range(nB):row.append((float((An*gB[lb]).sum(1).mean()),float((An*gB[lb][perm]).sum(1).abs().mean())))
            best=int(np.argmax([x[0] for x in row]))
            st['layers'].append(dict(la=la,best_lb=best,offset=best-la,best_diag=row[best][0],null_at_best=row[best][1],
                median_diag_other=float(np.median([x[0] for i,x in enumerate(row) if i!=best])),diag_by_lb=[round(x[0],4) for x in row]))
            ck();log('A la',la,'best',best,'off',best-la,round(row[best][0],3),f'{time.time()-t0:.0f}s')
        del gB
    # ---- B: sloty mapy
    idx=np.sort(np.random.default_rng(0).choice(ffp,min(NIDX,ffp),replace=False));perm=np.random.default_rng(1).permutation(idx)
    tw=idx[idx<ffc-ffp]
    doneB={(x['la'],x['cl']) for x in st['slots']}
    for la in range(nA):
        cls=[c for c in IC.child_layers(la) if (la,c) not in doneB]
        if not cls:continue
        gP=rows(Wp,f'{pp}layers.{la}.mlp.gate_proj.weight',idx)[:,:d];uP=rows(Wp,f'{pp}layers.{la}.mlp.up_proj.weight',idx)[:,:d]
        dP=cols(Wp,f'{pp}layers.{la}.mlp.down_proj.weight',idx)[:d].T
        for cl in cls:
            k=f'{pc}layers.{cl}.mlp.';gC=rows(Wc,k+'gate_proj.weight',idx)[:,:d];gCp=rows(Wc,k+'gate_proj.weight',perm)[:,:d]
            uC=rows(Wc,k+'up_proj.weight',idx)[:,:d];dC=cols(Wc,k+'down_proj.weight',np.concatenate([idx,perm]))[:d].T
            s=dict(la=la,cl=cl,offset=cl-la,cos_gate=mcos(gP,gC),null_gate=mcos(gP,gCp),cos_up=mcos(uP,uC),cos_down=mcos(dP,dC[:len(idx)]),
                   null_down=mcos(dP,dC[len(idx):]),frac_down_gt_0_3=float((F.cosine_similarity(dP,dC[:len(idx)],dim=-1)>0.3).float().mean()))
            if len(tw):
                gT=rows(Wc,k+'gate_proj.weight',tw+ffp)[:,:d];s['cos_gate_twin']=mcos(gP[:len(tw)],gT)
            if types:s['types']=[types[0][la],types[1][cl]]
            st['slots'].append(s);ck();log('B',f'L{la}->L{cl}',{a:round(v,3) for a,v in s.items() if isinstance(v,float)},f'{time.time()-t0:.0f}s')
    lin=dict(layers=st['layers'],slots=st['slots'],slots_complete=True)
    mp=IC.check_map(lin,ref=ref)
    if types:
        lt=IC.check_layer_types(types[0],types[1]);mp['layer_types']=lt
        if not lt['ok']:mp['verdict']='MAP_NOT_CONFIRMED';mp['bad'].append('layer types')
    # H1 dla warstw 8-23: który slot ma najwyższy średni cos(down)
    best={}
    for s in st['slots']:
        if len(IC.child_layers(s['la']))>1 and (s['la'] not in best or s['cos_down']>best[s['la']][1]):best[s['la']]=(s['offset'],s['cos_down'])
    out=dict(parent=IC.PARENT,child=IC.CHILD,pair=IC.PAIR,small=IC.SMALL,sig=sig,map=mp,best_slot_by_mean_cos_down={str(k):v for k,v in best.items()},
             ref=os.path.relpath(IC.REF_LINEAGE,IC.ROOT) if ref else None,seconds=time.time()-t0,
             files_parent=sorted({str(p) for p in Wp.keys.values()}) if Wp.sd is None else 'in-memory',
             files_child=sorted({str(p) for p in Wc.keys.values()}) if Wc.sd is None else 'in-memory',
             layers=st['layers'],slots=st['slots'],verdict=mp['verdict'])
    IC.save(out_f,out);out_f.with_suffix('.partial.json').unlink(missing_ok=True);log('MAP',mp['verdict'],mp['bad'][:6]);return out
def types_of(name):
    from transformers import AutoConfig
    c=AutoConfig.from_pretrained(IC.model_dir(name));c=getattr(c,'text_config',c);return list(c.layer_types)
def main():
    IC.lowprio(1,idle=True)
    out_f=IC.O/('lineage_small.json' if IC.SMALL else f'lineage_{IC.PAIR}.json')
    Wp=Weights(IC.model_dir(IC.PARENT));Wc=Weights(IC.model_dir(IC.CHILD))
    if not Wp.keys or not Wc.keys:raise SystemExit(f'REFUSE: brak safetensors ({IC.model_dir(IC.PARENT)} / {IC.model_dir(IC.CHILD)}) -- pobieranie?')
    ref=IC.load(IC.REF_LINEAGE) if (IC.PAIR=='post' and not IC.SMALL) else None
    run(Wp,Wc,out_f,ref=ref,types=(types_of(IC.PARENT),types_of(IC.CHILD)))
def selftest():
    """syntetyczna para: dziecko zbudowane z rodzica wg mapy smoke ('0-1:0;2-5:0,4,8;6-7:8') -> MAP_CONFIRMED;
    para niezależnych modeli -> MAP_NOT_CONFIRMED. Wagi w pamięci (Weights(sd=...)), bez dysku."""
    IC.lowprio(1,idle=True)
    from atlas.stream_qwen35 import tiny_config,tiny_model
    spec='0-1:0;2-5:0,4,8;6-7:8';dm=IC.parse_spec(spec)
    P=tiny_model(tiny_config(8,64,48,97),0);C=tiny_model(tiny_config(16,64,64,97),1);X=tiny_model(tiny_config(16,64,64,97),2)
    sp=P.state_dict();sc={k:v.clone() for k,v in C.state_dict().items()};g=torch.Generator().manual_seed(0)
    for l,cs in dm.items():
        for c in cs:
            for nm in ('gate_proj','up_proj'):
                w=sp[f'model.layers.{l}.mlp.{nm}.weight'];sc[f'model.layers.{c}.mlp.{nm}.weight'][:48]=w+0.5*w.std()*torch.randn(w.shape,generator=g)
            w=sp[f'model.layers.{l}.mlp.down_proj.weight'];sc[f'model.layers.{c}.mlp.down_proj.weight'][:,:48]=w+0.5*w.std()*torch.randn(w.shape,generator=g)
    old=(IC.MAP_SPEC,IC.DEPTH_MAP);IC.MAP_SPEC,IC.DEPTH_MAP=spec,dm
    try:
        tmp=Path(os.environ.get('TEMP','.'))
        a=run(Weights(sd=sp),Weights(sd=sc),tmp/'i35_lin_selftest_a.json',R=32,NIDX=40,step=1,log=lambda *x:None)
        b=run(Weights(sd=sp),Weights(sd={k:v for k,v in X.state_dict().items()}),tmp/'i35_lin_selftest_b.json',R=32,NIDX=40,step=1,log=lambda *x:None)
    finally:IC.MAP_SPEC,IC.DEPTH_MAP=old
    ok=a['verdict']=='MAP_CONFIRMED' and b['verdict']=='MAP_NOT_CONFIRMED' and len(a['slots'])==16
    print('SELFTEST heavy_I35_lineage',ok,a['verdict'],a['map']['bad'][:3],b['verdict'],len(a['slots']));return ok
if __name__=='__main__':
    if '--selftest' in sys.argv:sys.exit(0 if selftest() else 1)
    main()

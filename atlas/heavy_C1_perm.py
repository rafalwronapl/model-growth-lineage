"""C1 (RECHECK 10.11): does 'no same-index copying' imply independent training? Permutation-invariant lineage test.

The index detector (atlas/lineage.py) only sees growth that keeps neuron indices. A model built from another with
PERMUTED MLP neurons would escape it. Here every neuron of A is compared with ALL neurons of B (max |cos| of gate_proj rows,
hidden dims truncated to min(d_A, d_B)), i.e. invariant to any permutation of MLP neurons (not to a rotation of the residual
basis - stated limitation).
Pairs (all previously 'no index copying', plus two positive controls):
  Qwen/Qwen3-8B -> Qwen/Qwen3-14B ; Qwen/Qwen2.5-7B -> Qwen/Qwen2.5-14B ; allenai/OLMo-2-1124-7B -> allenai/OLMo-2-1124-13B ;
  Qwen/Qwen2.5-0.5B -> Qwen/Qwen2.5-1.5B ; HuggingFaceTB/SmolLM2-360M -> HuggingFaceTB/SmolLM2-1.7B ;
  positive control SAME WIDTH   Qwen/Qwen2.5-14B -> Qwen/Qwen2.5-32B (5120=5120, index copy known, offset +16; must pass);
  positive control WIDTH GROWTH Qwen/Qwen3.5-9B-Base -> Qwen/Qwen3.5-27B (4096 -> 5120, index copy known:
  analysis/atlas/lineage/Qwen_Qwen3.5-9B-Base__Qwen_Qwen3.5-27B.json, d_used=4096).
Per pair: A layers at relative depth 0.25/0.5/0.75 (R=256 first A neurons each). B layers: EVERY C1_LAYER_STEP-th layer of B
  (env, default 2 = every second layer) over the WHOLE depth - not a window at the same relative depth. Each B layer is
  fetched once and compared with all three A layers.
Statistic: median over A neurons of max_j |cos(a_i, b_j)|. NULL: the same with the hidden coordinates of A randomly permuted
  (destroys any shared residual basis, keeps norms/marginals) - 3 seeds.
CRITERION: 'permuted lineage' for a pair if, at >= 2 of 3 A depths, some scanned B layer has statistic > 3 x its null mean
  AND >= 10% of A neurons with max|cos| > 0.5.
  Same-width control fails -> verdict INVALID. Width-growth control fails -> every negative pair with d_A != d_B is
  'UNTESTABLE_WIDTH_CHANGE', not 'no lineage'. Because of the truncation to the first min(d_A,d_B) axes, even with the width
  control passing the conclusion is LIMITED to width growth that preserves the first d_A residual axes (as Qwen3.5 does);
  growth that inserts/rotates axes is not covered. 'No lineage' is never a claim of independent training in general.
  With step 2 a copy sitting only on odd B layers can be missed at one depth (the rule needs 2 of 3 depths).
Network: HTTP range requests (remote_weight_search.fetch), streamed in chunks of 2048 rows; nothing written to models/.
  Checkpoint after every (pair, B layer). Output analysis/atlas/heavy_1110/C1/result.json
Poprawka 10.11 po PRERUN_REVIEW (B1): okno +-1 na wzglednej glebokosci (nie obejmowalo kopii +16 w kontroli pozytywnej)
  zastapione przegladem wszystkich warstw B co C1_LAYER_STEP; dodana kontrola pozytywna z rozrostem szerokosci;
  werdykt rozdziela 'brak dziedziczenia' od 'nietestowalne przy zmianie szerokosci'.
# 11.11 Fable K1 (poprawka PRZED biegiem; zamrozona przed pobraniem jakiejkolwiek pary negatywnej):
  Kolejnosc: najpierw kontrola tej samej szerokosci, potem kontrola rozrostu szerokosci. Wszystkie pary negatywne maja
  d_A != d_B, wiec:
   - kontrola tej samej szerokosci nie wykryta (stara regula 0.5) -> verdict 'INVALID_SAME_WIDTH_CONTROL', KONIEC bez par negatywnych;
   - kontrola rozrostu szerokosci nie przechodzi -> verdict 'UNTESTABLE_WIDTH_CONTROL', KONIEC bez pobierania par negatywnych.
  Kontrola rozrostu PRZECHODZI iff na >= 2 z 3 glebokosci A najlepsza warstwa B (max stat) ma stat > 3 x null ORAZ
   q50(max|cos| kontroli) > q99(null tej warstwy) (polowa neuronow kontroli powyzej 99. percentyla nulla).
  Prog dla par ze zmiana szerokosci t_W (kalibrowany WYLACZNIE na kontroli, zapisany w result['width_threshold'] przed
   para negatywna): t_W = max( mediana po przechodzacych glebokosciach q10(max|cos| kontroli na najlepszej warstwie),
   max po tych glebokosciach q99(null) ).  Trafienie na glebokosci pary ze zmiana szerokosci: jakas warstwa B ma
   stat > 3 x null ORAZ frac(max|cos| > t_W) >= 0.10 ORAZ frac >= 5 x frac_null(max|cos| > t_W) (null = 1. permutacja).
   Rodowod: >= 2 z 3 glebokosci (jak dotad). Pary tej samej szerokosci (brak wsrod negatywnych) - stara regula 0.5.
  Per warstwa zapisywane sa wartosci max|cos| neuronow A (best_vals) i 1. permutacji nulla (null_vals) oraz kwantyle.
  Siec: kazde zadanie HTTP sprawdza status (200/206; 200 przy zadaniu Range = blad, serwer zignorowal zakres)."""
import json,os,time
import numpy as np,torch
from atlas.heavy_common import *
from atlas.lineage import index,gate_spec,nlayers
from atlas.remote_weight_search import fetch
import atlas.remote_weight_search as RWS
_raw_get=RWS.S.get
def _checked_get(url,**kw):   # 11.11 Fable K1: HTTP status check for every request (fetch + safetensors headers)
    r=_raw_get(url,**kw);rng=(kw.get('headers') or {}).get('Range')
    if r.status_code not in (200,206) or (rng and r.status_code!=206):
        raise RuntimeError(f'HTTP {r.status_code} for {url} range={rng}')
    return r
RWS.S.get=_checked_get
POS_SAME=('Qwen/Qwen2.5-14B','Qwen/Qwen2.5-32B');POS_WIDTH=('Qwen/Qwen3.5-9B-Base','Qwen/Qwen3.5-27B')
PAIRS=[POS_SAME,POS_WIDTH,('Qwen/Qwen3-8B','Qwen/Qwen3-14B'),('Qwen/Qwen2.5-7B','Qwen/Qwen2.5-14B'),('allenai/OLMo-2-1124-7B','allenai/OLMo-2-1124-13B'),
       ('Qwen/Qwen2.5-0.5B','Qwen/Qwen2.5-1.5B'),('HuggingFaceTB/SmolLM2-360M','HuggingFaceTB/SmolLM2-1.7B')]
CONTROLS={'|'.join(POS_SAME),'|'.join(POS_WIDTH)}
R_A=256 if not SMOKE else 32
STEP=int(os.environ.get('C1_LAYER_STEP','2') or 2)
QS=(0.25,0.5,0.75)
def best_cos(Ans,loc,lb,d,perms):
    """Ans: {q: normalized A rows (R,d)}. One pass over B layer lb -> {q: (best, [null per perm])}."""
    url,base,spec,ff=gate_spec(loc,lb);CH=2048;n=ff if not SMOKE else min(ff,2048)
    best={q:torch.zeros(An.shape[0]) for q,An in Ans.items()};bn={q:[torch.zeros(An.shape[0]) for _ in perms] for q,An in Ans.items()}
    for a in range(0,n,CH):
        Bc=torch.nn.functional.normalize(fetch(url,base,spec,(a,min(n,a+CH)))[:,:d],dim=1)
        for q,An in Ans.items():
            best[q]=torch.maximum(best[q],(An@Bc.T).abs().max(1).values)
            for k,p in enumerate(perms):bn[q][k]=torch.maximum(bn[q][k],(An[:,p]@Bc.T).abs().max(1).values)
        del Bc
    return {q:(best[q],bn[q]) for q in Ans}
def _depth_rule(L,q,thr=None):   # 11.11 Fable K1
    """rows of one A depth over scanned B layers; thr None = old rule (frac>0.5), else width threshold t_W."""
    out=[]
    for lb,v in L.items():
        x=dict(lb=int(lb),**{k:w for k,w in v[str(q)].items() if k not in ('best_vals','null_vals')})
        if thr is None:x['hit']=bool(x['stat']>3*x['null'] and x['frac_gt_0_5']>=0.10)
        else:
            b=np.array(v[str(q)]['best_vals']);nl=np.array(v[str(q)]['null_vals']);f=float((b>thr).mean());fn=float((nl>thr).mean())
            x.update(frac_gt_tW=f,null_frac_gt_tW=fn,hit=bool(x['stat']>3*x['null'] and f>=0.10 and f>=5*fn))
        out.append(x)
    return out
def width_calibration(P,qs):   # 11.11 Fable K1: computed ONLY from the width-growth control, frozen before any negative pair
    per={};ok=[]
    for q in qs:
        L=P['b_layers'];lb=max(L,key=lambda k:L[k][str(q)]['stat']);v=L[lb][str(q)]
        b=np.array(v['best_vals']);nl=np.array(v['null_vals'])
        e=dict(lb=int(lb),stat=v['stat'],null=v['null'],q10=float(np.quantile(b,0.10)),q50=float(np.quantile(b,0.5)),null_q99=float(np.quantile(nl,0.99)))
        e['pass']=bool(e['stat']>3*e['null'] and e['q50']>e['null_q99']);per[str(q)]=e
        if e['pass']:ok.append(e)
    need=2 if not SMOKE else 1;passed=len(ok)>=need
    tW=float(max(np.median([e['q10'] for e in ok]),max(e['null_q99'] for e in ok))) if passed else None
    return dict(per_depth=per,passed=passed,t_W=tW,rule='t_W=max(median q10 control best, max null q99) over passing depths',frozen_at=time.strftime('%Y-%m-%d %H:%M:%S'))
def classify(R):
    pos_same=R['pairs'].get('|'.join(POS_SAME),{}).get('lineage');pos_w=R['pairs'].get('|'.join(POS_WIDTH),{}).get('lineage');cls={}
    for k,v in R['pairs'].items():
        if k in CONTROLS or 'lineage' not in v:continue
        if v['lineage']:cls[k]='PERMUTED_LINEAGE'
        elif v.get('d_A')!=v.get('d_B') and pos_w is not True:cls[k]='UNTESTABLE_WIDTH_CHANGE'
        else:cls[k]='NO_LINEAGE_DETECTED'+('' if v.get('d_A')==v.get('d_B') else '_UNDER_AXIS_PRESERVING_GROWTH')
    return pos_same,pos_w,cls
def main():
    below_normal();torch.set_num_threads(2);O=outdir('C1');R=load(O/'result.json',None) or dict(item='C1',R=R_A,layer_step=STEP,pairs={})
    if R.get('verdict'):log('done');return
    assert R.get('layer_step')==STEP,('layer step differs from the checkpoint',R.get('layer_step'),STEP)
    pairs=PAIRS if not SMOKE else [PAIRS[-1]]
    assert PAIRS[0]==POS_SAME and PAIRS[1]==POS_WIDTH   # 11.11 Fable K1: controls first
    if not SMOKE and any(k not in CONTROLS for k in R['pairs']):assert 'width_threshold' in R,'negative pair present without frozen t_W'
    qs=QS if not SMOKE else (0.5,)
    for a,b in pairs:
        pk=f'{a}|{b}';P=R['pairs'].setdefault(pk,{})
        if 'lineage' in P:continue
        LA,LB=index(a),index(b);nA,nB=nlayers(LA),nlayers(LB)
        dA=gate_spec(LA,0)[2]['shape'][1];dB=gate_spec(LB,0)[2]['shape'][1];d=min(dA,dB);P.update(d_A=dA,d_B=dB,d_used=d,nA=nA,nB=nB)
        rng=np.random.default_rng(1110);perms=[torch.from_numpy(rng.permutation(d)) for _ in range(3)]
        Ans={};las={}
        for q in qs:
            la=int(round(q*(nA-1)));las[q]=la;url,base,spec,ff=gate_spec(LA,la)
            Ans[q]=torch.nn.functional.normalize(fetch(url,base,spec,(0,min(R_A,ff)))[:,:d],dim=1)
        lbs=list(range(0,nB,STEP))
        if SMOKE:lbs=lbs[:2]
        L=P.setdefault('b_layers',{})
        for lb in lbs:
            if str(lb) in L:continue
            res=best_cos(Ans,LB,lb,d,perms)
            L[str(lb)]={str(q):dict(stat=float(bst.median()),null=float(np.mean([x.median() for x in bn])),frac_gt_0_5=float((bst>0.5).float().mean()),
                q90=float(bst.quantile(0.9)),null_q99=float(bn[0].quantile(0.99)),
                best_vals=[round(float(z),5) for z in bst],null_vals=[round(float(z),5) for z in bn[0]]) for q,(bst,bn) in res.items()}   # 11.11 Fable K1
            log(pk,'lb',lb,{q_:{k_:w_ for k_,w_ in v_.items() if k_ not in ('best_vals','null_vals')} for q_,v_ in L[str(lb)].items()});save(O/'result.json',R)
        # 11.11 Fable K1: width-change pairs use the control-calibrated t_W; same-width pairs and controls the old 0.5 rule
        thr=None if (dA==dB or pk in CONTROLS) else (R['width_threshold']['t_W'] if not SMOKE else R.get('width_threshold',{}).get('t_W'))
        for q in qs:
            rows=_depth_rule(L,q,thr);hit=[x for x in rows if x['hit']]
            P[str(q)]=dict(la=las[q],best=max(rows,key=lambda x:x['stat']),hit=bool(hit),hit_layers=[x['lb'] for x in hit],threshold=thr if thr is not None else 'frac_gt_0_5')
        P['lineage']=sum(P[str(q)]['hit'] for q in qs)>=(2 if not SMOKE else 1)
        if pk=='|'.join(POS_WIDTH):
            if 'width_threshold' not in R:R['width_threshold']=width_calibration(P,qs)
            P['lineage_old_rule']=P['lineage'];P['lineage']=R['width_threshold']['passed']
        save(O/'result.json',R)
        # 11.11 Fable K1: early exit right after the controls (every negative pair has d_A != d_B)
        if pk=='|'.join(POS_SAME) and P['lineage'] is False and not SMOKE:
            R['verdict']='INVALID_SAME_WIDTH_CONTROL: same-width positive control not detected; negative pairs not fetched'
            save(O/'result.json',R);log(R['verdict']);return
        if pk=='|'.join(POS_WIDTH) and not R['width_threshold']['passed']:
            R['verdict']='UNTESTABLE_WIDTH_CONTROL: width-growth control fails the frozen separability rule; width-change pairs not fetched (no lineage claim either way)'
            save(O/'result.json',R);log(R['verdict']);return
    pos_same,pos_w,cls=classify(R)
    R['classification']=cls;R['controls']=dict(same_width=pos_same,width_growth=pos_w)
    neg=[k for k,c in cls.items() if c=='PERMUTED_LINEAGE'];unt=[k for k,c in cls.items() if c=='UNTESTABLE_WIDTH_CHANGE']
    R['verdict']=('INVALID: same-width positive control not detected; ' if pos_same is False else '')+\
        ('width-growth control not detected -> width-change pairs untestable; ' if pos_w is False else '')+\
        f"permuted lineage found in {len(neg)} of {len(cls)} 'no-copy' pairs: {neg}; untestable (width change): {unt}; "+\
        "'no lineage' limited to growth preserving the first d_A axes"
    save(O/'result.json',R);log(R['verdict'])
if __name__=='__main__':main()

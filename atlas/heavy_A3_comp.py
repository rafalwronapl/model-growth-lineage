"""A3 generalisation (DROGI A3/6): is the compensation/amplification ratio inherited by depth copies 14B -> 32B?

Pairs: analysis/atlas/lineage/COMP_PAIRS_FROZEN.json (51 pairs parent 14B L{l}N{n} -> copy 32B L{l+16}N{n}, frozen 09.11 before
  any r measurement; sha256 of the file is checked and stored). Twins are NOT measured (scope: parent vs old copy).
Measurement: atlas.decomp_pron machinery (layer streaming, one decoder layer in memory, exact last-token ablation, frozen-
  denominator direct term a). Prompts: paper_gen fresh sets, 60 per class, seed 11. concept -> task:
  female/male/pronoun_so -> pronoun_so; plural_verb/singular_verb/attractor/sva_was -> sva; yes/no/yesno -> yesno;
  capital -> capital; blank -> blank; reflexive -> reflexive.  6 matched controls per neuron (|act| and ||w_down||).
Cell = (pair, class of the task). r = 1 - d_full / a  (share of the direct term cancelled downstream; r>0 compensation,
  r<0 amplification), computed from class means.
ALL cells with |a| >= 0.3 in BOTH parent and copy are included (no selection by agreement; audit 10.11: M3 skipped the
  discordant L41N5510|male 5%->31%). Cells failing |a| >= 0.3 are reported but not used.
Tests (frozen before the run, 10.11):
  T-corr: Pearson and Spearman corr(r_parent, r_copy) over included cells, vs NULL of unrelated pairings: 10000 PAIR-LEVEL
     permutations WITHIN TASK (each pair is mapped to another pair of the same task; a cell takes the copy r of the SAME CLASS
     of the permuted pair; if that cell is absent, a random cell of the same (task, cls)). The null keeps task/class means.
     p = share of null corr >= observed. 'Inherited ratio' supported only if p < 0.05 AND observed corr > null p95.
     Kill (DROGI A3/6): corr not above null. Reported: SE of corr (bootstrap over parent neurons).
  T-equiv: equivalence margin FIXED at +-10 percentage points: share of cells with |r_copy - r_parent| <= 0.10, and
     95% CI of the median |difference| from a bootstrap over PAIRS (parent neurons; all their cells together).
     YES if CI upper <= 0.10; NO only if CI lower > 0.10 AND median per-cell SE of r <= 0.05 (SE of r per cell from a
     bootstrap over entities = paper_gen blocks within the class); otherwise INCONCLUSIVE (noise too large).
  Secondary variant (not the primary verdict): cells selected by the parent only (|a_parent| >= 0.3), to avoid selection on
     the copy's outcome. Layer-shift control (l+15/l+17) of the frozen rule is NOT run (cost); stated as a deviation.
Poprawka 10.11 po PRERUN_REVIEW: null w obrebie (task, cls) z permutacja na poziomie par (bylo: losowanie per komorke z
  powtorzeniami bez dopasowania zadania); bootstrap po parach (bylo: po komorkach); SE r po encjach; NO->INCONCLUSIVE przy
  szerokim CI / duzym szumie; wariant doboru tylko po rodzicu.
# 11.11 Fable W3 (frozen BEFORE the run; no extra forwards, analysis only):
  Second CO-PRIMARY test T-layer (controls depth: r may simply track layer):
    observed = Pearson corr of LAYER-DEMEANED r (r_parent and r_copy each minus the mean over included cells of the same
      copy layer; parent layer = copy layer - 16, so the grouping is identical);
    NULL = 10000 pair-level re-pairings WITHIN (task, copy layer +-1): every pair gets a partner drawn uniformly from the
      OTHER pairs of the same task whose copy layer differs by <= 1 (sampling, not a strict permutation); the cell takes the
      partner's copy value of the SAME CLASS, fallback = random cell of the same (task, cls) within layer +-1, else the
      same (task, cls). Pairs with no partner keep their own value (counted in layer_null_no_partner_share; they can only
      make the null more conservative). The null is applied to the layer-demeaned values.
    passes iff p < 0.05 AND observed > null p95.  Raw (not demeaned) corr under the layer null is reported descriptively.
  'Inherited ratio' SUPPORTED only if BOTH T-corr (within-task null) AND T-layer pass; otherwise NOT supported.
Output: analysis/atlas/heavy_1110/A3/ (decomp json per task/model, caches, result.json with 'verdict')."""
import sys,json,hashlib
import numpy as np,torch
from atlas.heavy_common import *
from atlas import decomp_pron as DP
from atlas import paper_gen as G
from atlas.stream_redundancy import Shim
from transformers import AutoTokenizer
DP.update_doc=lambda res:None     # never touch docs/DEKOMPOZYCJA_32B
FROZ=ROOT/'analysis'/'atlas'/'lineage'/'COMP_PAIRS_FROZEN.json';FSHA='e5e7f640d668e0b90a57397c94635a8823722f18f3ba1650ed8a847d1c15c47c'
TASK={'female':'pronoun_so','male':'pronoun_so','pronoun_so':'pronoun_so','plural_verb':'sva','singular_verb':'sva','attractor':'sva','sva_was':'sva',
      'yes':'yesno','no':'yesno','yesno':'yesno','capital':'capital','blank':'blank','reflexive':'reflexive'}
PER=60 if not SMOKE else 4;NCTRL=6 if not SMOKE else 1
def main():
    below_normal();torch.set_num_threads(3);O=outdir('A3');R=load(O/'result.json',None) or dict(item='A3',runs={})
    if R.get('verdict'):log('done');return
    raw=FROZ.read_bytes();sh=hashlib.sha256(raw).hexdigest();assert sh==FSHA,('frozen pairs file changed',sh);R['frozen_sha256']=sh
    F=json.loads(raw);pairs=F['pairs']
    if SMOKE:pairs=[p for p in pairs if TASK[p['concept']]=='capital'][:1]
    bytask={}
    for p in pairs:bytask.setdefault(TASK[p['concept']],[]).append(p)
    for which,model,key in (('parent','Qwen2.5-14B','parent'),('parent','Qwen2.5-32B','copy')):
        for task,ps in sorted(bytask.items()):
            rk=f'{model}|{task}'
            if R['runs'].get(rk)=='done':continue
            spec=dict(task=task,per_class=PER,n_ctrl=NCTRL,seed=11,pairs=sorted({p[key] for p in ps}))
            spec['_key']=DP.sha(dict(pairs=spec['pairs'],task=task,per_class=PER,n_ctrl=NCTRL,seed=11));spec['_model']=model
            out_f=O/f'decomp_{key}_{task}.json';res=load(out_f,None) or {}
            if res.get('spec_key')!=spec['_key']:res=dict(spec_key=spec['_key'],spec={k:v for k,v in spec.items() if not k.startswith('_')},models={})
            S=DP.Stream(ROOT/'models'/model);shim=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
            rows=G.build_rows(shim,task,seed=11,per_class=PER);log(rk,'rows',len(rows),'neurons',len(spec['pairs']))
            DP.run_model(S,model,which,spec,rows,res,out_f,O/f'cache_{key}_{task}_{model}.pt',1200,2e-3);del S
            (O/f'cache_{key}_{task}_{model}.pt').unlink(missing_ok=True)   # caches of 32B are large; results are in the json
            R['runs'][rk]='done';save(O/'result.json',R)
    # ---- per-prompt class/entity labels (rebuilt deterministically; texts sha must match the stored decomp)
    lab={}
    for key,model in (('parent','Qwen2.5-14B'),('copy','Qwen2.5-32B')):
        shim=Shim(AutoTokenizer.from_pretrained(ROOT/'models'/model))
        for t in bytask:
            rows=G.build_rows(shim,t,seed=11,per_class=PER);Mx=load(O/f'decomp_{key}_{t}.json')['models']['parent']
            assert DP.sha([r['text'] for r in rows])==Mx['texts_sha256'],('rows differ from decomp',key,t)
            lab[(key,t)]=(np.array([r['cls'] for r in rows]),np.array([r['block'] for r in rows]))
    brng=np.random.default_rng(1011)
    def r_se(g,key,t,c,B=300):
        """SE of r=1-mean(d)/mean(a) for one cell: bootstrap over entities (blocks) within the class."""
        cl,bl=lab[(key,t)];m=cl==c;d=np.array(g['per_prompt']['zero']['d_full'])[m];a=np.array(g['per_prompt']['zero']['a_direct_frozen'])[m];b=bl[m]
        ub=np.unique(b);ix={u:np.where(b==u)[0] for u in ub};s=[]
        for _ in range(B):
            ii=np.concatenate([ix[u] for u in brng.choice(ub,len(ub))]);aa=a[ii].mean()
            if aa!=0:s.append(1-d[ii].mean()/aa)
        return float(np.std(s)) if len(s)>2 else None
    # ---- cells
    cells=[]
    for p in pairs:
        t=TASK[p['concept']];Pg=load(O/f'decomp_parent_{t}.json')['models']['parent']['groups'].get(p['parent']);Cg=load(O/f'decomp_copy_{t}.json')['models']['parent']['groups'].get(p['copy'])
        if not Pg or not Cg:continue
        for c in Pg['variants']['zero']['d_full']:
            ap=Pg['variants']['zero']['a_direct_frozen'][c]['mean'];ac=Cg['variants']['zero']['a_direct_frozen'][c]['mean']
            dp_=Pg['variants']['zero']['d_full'][c]['mean'];dc=Cg['variants']['zero']['d_full'][c]['mean']
            cells.append(dict(pair=p['parent'],copy=p['copy'],concept=p['concept'],task=t,cls=c,layer=int(p['copy'][1:].split('N')[0]),a_parent=ap,a_copy=ac,
                d_parent=dp_,d_copy=dc,r_parent=1-dp_/ap if ap else None,r_copy=1-dc/ac if ac else None,
                se_r_parent=r_se(Pg,'parent',t,c),se_r_copy=r_se(Cg,'copy',t,c),
                included=bool(abs(ap)>=0.3 and abs(ac)>=0.3),included_parent_only=bool(abs(ap)>=0.3 and ac)))
    R['cells']=cells;R['n_cells']=len(cells)
    from scipy.stats import pearsonr,spearmanr
    def tests(inc,tag):
        """null: pair-level permutation within task (partner = same class of the permuted pair; fallback = random cell of
        the same (task,cls)); bootstrap over parent neurons (all their cells together)."""
        rp=np.array([x['r_parent'] for x in inc]);rc=np.array([x['r_copy'] for x in inc]);obs=float(pearsonr(rp,rc)[0]);obs_s=float(spearmanr(rp,rc)[0])
        rng=np.random.default_rng(20261109);null=[];nfb=0
        where={(x['task'],x['pair'],x['cls']):i for i,x in enumerate(inc)};strat={};tp={}
        for i,x in enumerate(inc):
            strat.setdefault((x['task'],x['cls']),[]).append(i);L=tp.setdefault(x['task'],[])
            if x['pair'] not in L:L.append(x['pair'])
        NP=10000 if not SMOKE else 200
        for _ in range(NP):
            pm={t:dict(zip(ps,rng.permutation(ps))) for t,ps in tp.items()};perm=[]
            for i,x in enumerate(inc):
                j=where.get((x['task'],pm[x['task']][x['pair']],x['cls']))
                if j is None:j=int(rng.choice(strat[(x['task'],x['cls'])]));nfb+=1
                perm.append(j)
            null.append(pearsonr(rp,rc[perm])[0] if np.std(rc[perm])>0 else 0.0)
        null=np.nan_to_num(np.array(null));p=float((np.sum(null>=obs)+1)/(len(null)+1))
        diff=np.abs(rc-rp);share=float(np.mean(diff<=0.10))
        units=sorted({x['pair'] for x in inc});ix={u:[i for i,x in enumerate(inc) if x['pair']==u] for u in units};bs=[];bc=[]
        for _ in range(2000):
            ii=np.concatenate([ix[u] for u in rng.choice(units,len(units))]);bs.append(np.median(diff[ii]))
            if len(set(ii))>2 and np.std(rp[ii])>0 and np.std(rc[ii])>0:bc.append(pearsonr(rp[ii],rc[ii])[0])
        ci=[float(np.percentile(bs,2.5)),float(np.percentile(bs,97.5))]
        se=[v for x in inc for v in (x['se_r_parent'],x['se_r_copy']) if v is not None];mse=float(np.median(se)) if se else None
        inh_task=bool(p<0.05 and obs>np.percentile(null,95))
        # ---- 11.11 Fable W3: co-primary layer-controlled test
        lay=np.array([x['layer'] for x in inc]);rpd=rp.copy();rcd=rc.copy()
        for L_ in np.unique(lay):mk=lay==L_;rpd[mk]-=rp[mk].mean();rcd[mk]-=rc[mk].mean()
        obs_l=float(pearsonr(rpd,rcd)[0]) if np.std(rpd)>0 and np.std(rcd)>0 else 0.0
        play={x['pair']:x['layer'] for x in inc};ptask={x['pair']:x['task'] for x in inc}
        cand={u:[v for v in play if v!=u and ptask[v]==ptask[u] and abs(play[v]-play[u])<=1] for u in play}
        stratL={}
        for i,x in enumerate(inc):stratL.setdefault((x['task'],x['cls']),[]).append(i)
        nl_d=[];nl_raw=[];nopart=0;nfb_l=0
        for _ in range(NP):
            pm={u:(cand[u][int(rng.integers(len(cand[u])))] if cand[u] else u) for u in play};perm=[]
            for i,x in enumerate(inc):
                if not cand[x['pair']]:nopart+=1
                j=where.get((x['task'],pm[x['pair']],x['cls']))
                if j is None:
                    pool=[k for k in stratL[(x['task'],x['cls'])] if abs(inc[k]['layer']-x['layer'])<=1] or stratL[(x['task'],x['cls'])];j=int(rng.choice(pool));nfb_l+=1
                perm.append(j)
            nl_d.append(pearsonr(rpd,rcd[perm])[0] if np.std(rcd[perm])>0 and np.std(rpd)>0 else 0.0)
            nl_raw.append(pearsonr(rp,rc[perm])[0] if np.std(rc[perm])>0 else 0.0)
        nl_d=np.nan_to_num(np.array(nl_d));nl_raw=np.nan_to_num(np.array(nl_raw))
        p_l=float((np.sum(nl_d>=obs_l)+1)/(len(nl_d)+1));inh_layer=bool(p_l<0.05 and obs_l>np.percentile(nl_d,95))
        p_raw_l=float((np.sum(nl_raw>=obs)+1)/(len(nl_raw)+1))
        inh=bool(inh_task and inh_layer)
        eq='YES' if ci[1]<=0.10 else ('NO' if ci[0]>0.10 and mse is not None and mse<=0.05 else 'INCONCLUSIVE')
        sec=float(np.std(bc)) if bc else None
        T=dict(n=len(inc),n_pairs=len(units),pearson=obs,spearman=obs_s,pearson_se_pair_bootstrap=sec,null_mean=float(null.mean()),null_p95=float(np.percentile(null,95)),p=p,
            null_fallback_share=nfb/(NP*len(inc)),equiv_share_within_10pp=share,median_absdiff=float(np.median(diff)),median_absdiff_ci95_pair_bootstrap=ci,
            median_se_r_entity_bootstrap=mse,inherited='SUPPORTED' if inh else 'NOT supported',equivalence=eq,
            within_task_null_pass=inh_task,layer_test=dict(pearson_layer_demeaned=obs_l,null_mean=float(nl_d.mean()),null_p95=float(np.percentile(nl_d,95)),p=p_l,passes=inh_layer,
                raw_corr_under_layer_null_p=p_raw_l,raw_layer_null_p95=float(np.percentile(nl_raw,95)),no_partner_share=nopart/(NP*len(inc)),fallback_share=nfb_l/(NP*len(inc)),n_layers=int(len(np.unique(lay)))))   # 11.11 Fable W3
        T['text']=(f"[{tag}] corr(r_parent,r_copy)={obs:.2f} (SE {sec if sec is None else round(sec,2)}) vs null p95 {T['null_p95']:.2f}, p={p:.4f} (within-task null pass={inh_task}); layer-demeaned corr {obs_l:.2f} vs layer+-1 null p95 {T['layer_test']['null_p95']:.2f}, p={p_l:.4f} (pass={inh_layer}) -> inherited ratio {T['inherited']} (needs both); "
                   f"equivalence +-10pp {eq} (median |diff| {np.median(diff):.3f} CI {ci[0]:.3f}-{ci[1]:.3f}, median SE r {mse if mse is None else round(mse,3)}); cells {len(inc)}/{len(cells)}, pairs {len(units)}")
        return T
    inc=[x for x in cells if x['included']];inc2=[x for x in cells if x['included_parent_only']];R['n_included']=len(inc);R['n_included_parent_only']=len(inc2)
    if len(inc)<5:R['verdict']=f'too few cells with |a|>=0.3 ({len(inc)}); no test';save(O/'result.json',R);log(R['verdict']);return
    R['tests']=tests(inc,'both |a|>=0.3 (primary)')
    R['tests_parent_only']=tests(inc2,'|a_parent|>=0.3 only (secondary)') if len(inc2)>=5 else None
    R['verdict']=R['tests']['text']+(' || '+R['tests_parent_only']['text'] if R['tests_parent_only'] else '')
    save(O/'result.json',R);log(R['verdict'])
if __name__=='__main__':main()

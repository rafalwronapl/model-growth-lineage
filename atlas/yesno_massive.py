"""Massive yes/no decision neurons in small Qwen models (trop G#2 / audit F W1, 2026-11-08).

Questions (one script, three sub-commands):
 run <model> ...  : forwards with LAYER STREAMING (one decoder layer in memory, weights read from the local safetensors,
                    fp32 compute, 2 threads, BELOW_NORMAL). For every target neuron / combination / control on the yes/no
                    TEST rows (+ a fresh hash-disjoint object set, + truefalse for the 1.7B):
                    (1) activation per class at the last token (base run);
                    (2) ablation (zero at the last token, as in atlas.pipeline confirm) -> margin change per row, decomposed into
                        direct   = write of the zeroed neuron(s) through a FROZEN final-RMSNorm denominator (-a_n * w_down_n),
                        indirect = rest of the frozen-denominator change (later layers),
                        norm     = m(full) - m(frozen denominator)  (renormalisation term);
                    (3) bias vs discrimination: per-row shift of the oriented difference d = logit(Yes)-logit(No), its CV,
                        AUC(d) before/after (shift invariant), acc / balanced acc / constant-classifier acc, and the
                        one-parameter threshold shift of atlas.paper_skaner (oracle on all rows and 2-fold by block);
                    (4) combinations (gas/brake pair) : joint ablation vs sum of singles.
 atp              : (5) sign agreement and |delta|/|AtP| ratio of AtP vs actual zeroing as a function of |activation| from
                    ALL existing confirm.json + screen.npz (0 forwards).
 weights          : vocab-space write vectors z = (W_U * g_norm) @ w_down_n of the yes/no neurons across Qwen models
                    (including 14B/32B from the local shards; 0 forwards), their projections on Yes-No / True-False and
                    pairwise cosines over the shared vocabulary.
Outputs: analysis/atlas/yesno_massive/<model>.json (written after every task), atp_by_act.json, weights_crossmodel.json,
         summary.json (python -m atlas.yesno_massive summary). Progress log: analysis/atlas/yesno_massive/run_<model>.log.
Definitions: m = correct-minus-wrong margin = ((g * h / rms(h)) . (W_U[pos]-W_U[neg])), rms(h)=sqrt(mean h^2 + eps), h = final
residual at the last token. d = Yes-No oriented difference (= m for 'yes' rows, -m for 'no' rows). acc_const = max class share.
"""
import sys,json,time,math,hashlib,itertools
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from transformers import AutoConfig,AutoTokenizer
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas.tasks import PAIRS,OBJ
OUT=ROOT/'analysis'/'atlas'/'yesno_massive';OUT.mkdir(parents=True,exist_ok=True)
FRESH_OBJ=['kettle','drawer','ladder','basket']   # not in atlas.tasks.OBJ -> hash-disjoint fresh blocks
assert not set(FRESH_OBJ)&set(OBJ)
SPEC={
 'Qwen3-1.7B-Base':dict(path='models/Qwen3-1.7B-Base',atlas='Qwen3-1.7B-Base',arch='qwen3',targets=[(22,310),(27,3484),(21,4935)],
    combos=[[(22,310),(27,3484)],[(22,310),(21,4935)],[(22,310),(27,3484),(21,4935)]],tasks=['yesno','yesno_fresh','truefalse']),
 'qwen3-0.6b':dict(path='model',atlas='qwen3-0.6b',arch='qwen3',targets=[(25,1665),(21,1341),(27,840),(25,1229)],
    combos=[[(25,1665),(21,1341)],[(25,1665),(27,840)]],tasks=['yesno','yesno_fresh']),
 'Qwen3-0.6B-Instruct':dict(path='models/Qwen3-0.6B-Instruct',atlas='Qwen3-0.6B-Instruct',arch='qwen3',targets=[(25,1665),(21,1341),(27,840),(25,1229)],
    combos=[[(25,1665),(21,1341)],[(25,1665),(27,840)]],tasks=['yesno','yesno_fresh']),
 'Qwen2.5-0.5B':dict(path='models/Qwen2.5-0.5B',atlas='Qwen2.5-0.5B',arch='qwen2',targets=[(20,4548),(22,1502),(23,1979),(23,2539)],
    combos=[[(20,4548),(22,1502)]],tasks=['yesno','yesno_fresh']),
 'Qwen2.5-0.5B-Instruct':dict(path='models/Qwen2.5-0.5B-Instruct',atlas='Qwen2.5-0.5B-Instruct',arch='qwen2',targets=[(20,4548),(22,1502),(23,1979),(23,2539)],
    combos=[[(20,4548),(22,1502)]],tasks=['yesno','yesno_fresh']),
}
def lowprio(threads=2):
    torch.set_num_threads(threads)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception as e:print('nice failed',e,flush=True)
def nm(l,n):return f'L{l}N{n}'
# ---------------------------------------------------------------- weights / streaming
class Weights:
    def __init__(s,path):
        s.keys={}
        for f in sorted(Path(path).glob('*.safetensors')):
            with safe_open(str(f),'pt') as h:
                for k in h.keys():s.keys[k]=f
    def get(s,k):
        with safe_open(str(s.keys[k]),'pt') as h:return h.get_tensor(k).float()
    def rows(s,k,idx):
        """Selected rows of a 2-D tensor (fp32) without materialising the whole tensor."""
        with safe_open(str(s.keys[k]),'pt') as h:
            sl=h.get_slice(k);return torch.cat([sl[int(i):int(i)+1] for i in idx],0).float()
    def column(s,k,n):
        with safe_open(str(s.keys[k]),'pt') as h:
            sl=h.get_slice(k);return sl[:,int(n):int(n)+1].float()[:,0]
    def shape(s,k):
        with safe_open(str(s.keys[k]),'pt') as h:return tuple(h.get_slice(k).get_shape())
    def layer_sd(s,l):
        p=f'model.layers.{l}.';return {k[len(p):]:s.get(k) for k in s.keys if k.startswith(p)}
def modules(arch):
    if arch=='qwen3':
        from transformers.models.qwen3 import modeling_qwen3 as M;return M.Qwen3DecoderLayer,M.Qwen3RotaryEmbedding
    from transformers.models.qwen2 import modeling_qwen2 as M;return M.Qwen2DecoderLayer,M.Qwen2RotaryEmbedding
class Stream:
    """One decoder layer in memory; zeroing of neurons (input of mlp.down_proj, last token) per variant; capture of acts."""
    def __init__(s,path,arch):
        s.cfg=AutoConfig.from_pretrained(path,local_files_only=True);s.cfg._attn_implementation='sdpa';s.W=Weights(path)
        Layer,Rot=modules(arch);s.layer=Layer(s.cfg,0).eval();s.rot=Rot(s.cfg)
        for p in s.layer.parameters():p.requires_grad_(False)
        s.pnames=set(dict(s.layer.named_parameters()));s.L=s.cfg.num_hidden_layers;s.d=s.cfg.hidden_size;s.ff=s.cfg.intermediate_size
        s.g=s.W.get('model.norm.weight');s.eps=float(s.cfg.rms_norm_eps);s.tied='lm_head.weight' not in s.W.keys
        s.cur=0;s.zero=None;s.capture=None;s.cap={}
        s.layer.mlp.down_proj.register_forward_pre_hook(s._pre)
    def _pre(s,module,args):
        h=args[0]
        if s.capture:
            for n in s.capture.get(s.cur,[]):s.cap[(s.cur,n)]=h[:,-1,n].detach().clone()
        if s.zero and s.zero.get(s.cur):
            h=h.clone();h[:,-1,s.zero[s.cur]]=0;return (h,)
    def load(s,l):
        sd=s.W.layer_sd(l);assert set(sd)==s.pnames,(set(sd)^s.pnames)
        s.layer.load_state_dict(sd,strict=True);s.cur=l;return sd
    def step(s,x,zero=None,capture=None):
        s.zero=zero;s.capture=capture
        pos=torch.arange(x.shape[1])[None].expand(x.shape[0],-1)
        out=s.layer(x,position_embeddings=s.rot(x,pos));s.zero=None;s.capture=None
        return out[0] if isinstance(out,tuple) else out
    def embed(s,ids_list):
        uniq=sorted({i for ids in ids_list for i in ids});E=s.W.rows('model.embed_tokens.weight',uniq);pos={t:i for i,t in enumerate(uniq)}
        return torch.stack([E[[pos[i] for i in ids]] for ids in ids_list])
    def head_rows(s,tok_ids):
        k='model.embed_tokens.weight' if s.tied else 'lm_head.weight';return s.W.rows(k,tok_ids)
# ---------------------------------------------------------------- rows
def yesno_rows_fresh():
    rows=[]
    for o_,(x,y) in itertools.product(FRESH_OBJ,PAIRS):
        rows+=[dict(task='yesno_fresh',block=o_,text=f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',pos=' Yes',neg=' No',cls='yes',tpl='T0'),
               dict(task='yesno_fresh',block=o_,text=f'Statement: The {o_} is not {x}.\nQuestion: Is the {o_} {x}?\nAnswer:',pos=' No',neg=' Yes',cls='no',tpl='T1neg'),
               dict(task='yesno_fresh',block=o_,text=f'Statement: The {o_} is {x}.\nQuestion: Is the {o_} {y}?\nAnswer:',pos=' No',neg=' Yes',cls='no',tpl='T2other')]
    return rows
def template_of(r):
    """yesno: T0 = affirmative/same adjective (yes), T1neg = negated statement (no), T2other = other adjective (no); truefalse: T0 (true) / T1other (false)."""
    if r['task'].startswith('yesno'):return 'T0' if r['cls']=='yes' else ('T1neg' if ' is not ' in r['text'] else 'T2other')
    return 'T0' if r['cls']=='true' else 'T1other'
def load_rows(spec):
    d=json.load(open(ROOT/'analysis'/'atlas'/spec['atlas']/'dataset.json',encoding='utf-8'));test=[r for r in d if r['split']=='TEST'];rows=[]
    for t in spec['tasks']:
        if t=='yesno_fresh':rows+=yesno_rows_fresh();continue
        ex=[dict(r,tpl=template_of(r)) for r in test if r['task']==t]
        rng=np.random.default_rng(7);sub={id(ex[i]) for i in rng.permutation(len(ex))[:96]}   # the confirm.json subsample (pipeline.test_rows)
        if t=='truefalse':ex=[r for r in ex if id(r) in sub]
        for r in ex:r['in_confirm96']=id(r) in sub
        rows+=ex
    return rows
# ---------------------------------------------------------------- controls from screen.npz
def massive_placebo(spec,layers,exclude):
    """Per layer: neuron with the largest |class-weighted mean activation| on yes/no FIT (screen.npz), excluding targets."""
    D=np.load(ROOT/'analysis'/'atlas'/spec['atlas']/'screen.npz');ck=list(D['class_keys']);CM=D['class_act'];cn=D['class_n']
    ks=[i for i,k in enumerate(ck) if k.startswith('yesno|')];w=np.array([cn[i] for i in ks],float)
    out={}
    for l in layers:
        A=np.stack([CM[i][l] for i in ks]);mean=(A*w[:,None]).sum(0)/w.sum();order=np.argsort(-np.abs(mean))
        n=next(int(k) for k in order if (l,int(k)) not in exclude);out[l]=dict(neuron=n,mean_act_fit=float(mean[n]),rank=1,p99_layer=float(np.percentile(np.abs(mean),99)))
    return out
# ---------------------------------------------------------------- run
def run(model,threads=2,smoke=None,mode='full'):
    """smoke=<dir>: keep every 12th row per task and write to <dir>/<model>.json (equivalence/timing test only).
    mode='pairs': yesno only, variants = base + members of the combos + combos, output <model>__pairs.json (chain test with
    activations of the watched neurons recorded under every variant)."""
    spec=dict(SPEC[model]);lowprio(threads);t0=time.time();od=Path(smoke) if smoke else Path(__import__('os').environ.get('YN_OUTDIR',str(OUT)));od.mkdir(parents=True,exist_ok=True)
    tag='' if mode=='full' else f'__{mode}'
    if mode=='chat':tag+=__import__('os').environ.get('YN_CHAT_TAG','')
    if mode=='pairs':spec['tasks']=['yesno'];spec['targets']=sorted({tuple(x) for c in spec['combos'] for x in c})
    outf=od/f'{model}{tag}.json';logf=od/f'run_{model}{tag}.log'
    def log(*a):
        s=time.strftime('%H:%M:%S ')+' '.join(map(str,a));print(s,flush=True)
        with open(logf,'a',encoding='utf-8') as f:f.write(s+'\n')
    path=ROOT/spec['path'];S=Stream(path,spec['arch']);tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    targets=[tuple(x) for x in spec['targets']];tl=sorted({l for l,_ in targets})
    rng=np.random.default_rng(2026);rand_ctrl={l:int(rng.integers(S.ff)) for l in tl}
    plc=massive_placebo(spec,tl,set(targets));
    V=[('base',{})]+[(nm(l,n),{l:[n]}) for l,n in targets]
    V+=[('+'.join(nm(l,n) for l,n in c),{l:[n for ll,n in c if ll==l] for l in {l for l,_ in c}}) for c in spec['combos']]
    if mode=='full' or (mode=='chat' and __import__('os').environ.get('YN_CHAT_CTRL')=='1'):V+=[(f'ctrl_rand:{nm(l,n)}',{l:[n]}) for l,n in rand_ctrl.items()]+[(f'ctrl_massive:{nm(l,v["neuron"])}',{l:[v['neuron']]}) for l,v in plc.items()]
    watch={l:sorted({n for _,z in V for n in z.get(l,[])}) for l in tl};L0=min(tl)
    rows=load_rows(spec)
    if smoke:rows=[r for t in spec['tasks'] for r in [x for x in rows if x['task']==t][::12]]
    if mode=='chat':  # D4 (09.11): same rows wrapped in the model's chat template, answer token without leading space
        for r in rows:
            INS=__import__('os').environ.get('YN_CHAT_INSTR','1')=='1';SPC=__import__('os').environ.get('YN_CHAT_SPACE','0')=='1'  # T13 (09.11): split the 3 changes
            q=r['text'].rsplit(chr(10)+'Answer:',1)[0]+(chr(10)+'Answer with Yes or No.' if INS else chr(10)+'Answer:')
            try:r['text']=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            except TypeError:r['text']=tok.apply_chat_template([{'role':'user','content':q}],tokenize=False,add_generation_prompt=True)
            r['pos']=r['pos'] if SPC else r['pos'].strip();r['neg']=r['neg'] if SPC else r['neg'].strip()
    for r in rows:r['ids']=tok(r['text'],add_special_tokens=False)['input_ids'];r['pos_id']=tok(r['pos'],add_special_tokens=False)['input_ids'][0];r['neg_id']=tok(r['neg'],add_special_tokens=False)['input_ids'][0]
    toks=sorted({r['pos_id'] for r in rows}|{r['neg_id'] for r in rows});HR=S.head_rows(toks);hrow={t:HR[i] for i,t in enumerate(toks)}
    rev=None
    try:rev=json.load(open(path/'DOWNLOAD_PROVENANCE.json')).get('revision')
    except Exception:pass
    meta=dict(model=model+tag,mode=mode,path=str(path),arch=spec['arch'],revision=rev,dtype='fp32 (bf16 checkpoint)',attn='sdpa causal',threads=threads,L=S.L,d=S.d,ff=S.ff,eps=S.eps,tied_head=S.tied,
              targets=[nm(l,n) for l,n in targets],variants=[v for v,_ in V],controls=dict(random={nm(l,n):'seeded rng 2026' for l,n in rand_ctrl.items()},massive_placebo={nm(l,v['neuron']):v for l,v in plc.items()}),
              fresh_objects=FRESH_OBJ,n_rows={t:sum(r['task']==t for r in rows) for t in spec['tasks']},started=time.strftime('%Y-%m-%d %H:%M:%S'),
              definitions=dict(m='correct-minus-wrong margin through final RMSNorm and two head rows',d='Yes-No (True-False) oriented difference',
                               delta_total='m_var - m_base',delta_frozen='m with h_var but rms(h_base) minus m_base',delta_direct='(g*(-a_n w_down_n)).dw / rms(h_base) summed over zeroed neurons',
                               delta_indirect='delta_frozen - delta_direct',delta_norm='delta_total - delta_frozen'))
    res=json.load(open(outf)) if outf.exists() else dict(meta=meta,tasks={})
    res['meta']=meta;log('start',model,'rows',meta['n_rows'],'variants',len(V),'L0',L0,'watch',{l:len(v) for l,v in watch.items()})
    for task in spec['tasks']:
        if task in res['tasks'] and res['tasks'][task].get('done'):log('skip done',task);continue
        tr=[r for r in rows if r['task']==task];groups={}
        for i,r in enumerate(tr):groups.setdefault(len(r['ids']),[]).append(i)
        H={g:S.embed([tr[i]['ids'] for i in idx]) for g,idx in groups.items()};HV={};ACT={};ACTV={};WCOL={}
        with torch.inference_mode():
            for l in range(S.L):
                sd=S.load(l)
                for n in watch.get(l,[]):WCOL[(l,n)]=sd['mlp.down_proj.weight'][:,n].clone()
                del sd
                for g in groups:
                    if l<L0:H[g]=S.step(H[g])
                    else:
                        if l==L0:HV[g]={}
                        for v,z in V:
                            x=H[g] if l==L0 else HV[g][v]
                            HV[g][v]=S.step(x,zero=z if z else None,capture=watch)   # acts captured BEFORE zeroing, for every variant
                            for k,a in S.cap.items():
                                if v=='base':ACT.setdefault(k,{})[g]=a.clone()
                                else:ACTV.setdefault(v,{}).setdefault(k,{})[g]=a.clone()
                            S.cap={}
                if l==L0:H={}
                if l%7==0 or l==S.L-1:log(task,'layer',l,f'{time.time()-t0:.0f}s')
            # readout
            rowmap={}
            for g,idx in groups.items():
                hb=HV[g]['base'][:,-1];rb=torch.sqrt(hb.pow(2).mean(-1)+S.eps)
                dw=torch.stack([hrow[tr[i]['pos_id']]-hrow[tr[i]['neg_id']] for i in idx])    # (n,d)
                mb=((S.g*hb/rb[:,None])*dw).sum(-1)
                for j,i in enumerate(idx):
                    r=tr[i];y=1 if r['cls'] in('yes','true') else -1
                    rowmap[i]=dict(i=i,task=task,block=r['block'],cls=r['cls'],tpl=r['tpl'],y=y,in_confirm96=r.get('in_confirm96'),text=r['text'],
                             base=dict(m=float(mb[j]),rms=float(rb[j])),act={nm(l,n):float(ACT[(l,n)][g][j]) for (l,n) in ACT},var={})
                for v,z in V:
                    if v=='base':continue
                    hv=HV[g][v][:,-1];rv=torch.sqrt(hv.pow(2).mean(-1)+S.eps)
                    mv=((S.g*hv/rv[:,None])*dw).sum(-1);mf=((S.g*hv/rb[:,None])*dw).sum(-1)
                    direct=torch.zeros(len(idx))
                    for l,ns in z.items():
                        for n in ns:
                            a=ACT[(l,n)][g];direct+=((S.g*(-a[:,None]*WCOL[(l,n)][None,:]))*dw).sum(-1)/rb
                    for j,i in enumerate(idx):
                        rowmap[i]['var'][v]=dict(m=float(mv[j]),m_frozen=float(mf[j]),rms=float(rv[j]),direct=float(direct[j]),
                                                 act={nm(l,n):float(ACTV[v][(l,n)][g][j]) for (l,n) in ACTV.get(v,{}) if g in ACTV[v][(l,n)]})  # watched acts under this variant (zeroed neuron itself: pre-zero value)
        per_row=[rowmap[i] for i in sorted(rowmap)]
        res['tasks'][task]=dict(done=True,n=len(per_row),rows=per_row,seconds=time.time()-t0)
        json.dump(res,open(outf,'w'),indent=0);log('saved',task,len(per_row),'rows',f'{time.time()-t0:.0f}s')
        del HV,H,ACT,ACTV
    res['meta']['finished']=time.strftime('%Y-%m-%d %H:%M:%S');res['meta']['seconds']=time.time()-t0
    json.dump(res,open(outf,'w'),indent=0);log('done',model,f'{time.time()-t0:.0f}s')
# ---------------------------------------------------------------- analysis of saved rows
def auc(d,y):
    """P(d_pos > d_neg) with ties 0.5 (Mann-Whitney)."""
    p=np.asarray(d)[np.asarray(y)>0];n=np.asarray(d)[np.asarray(y)<0]
    if len(p)==0 or len(n)==0:return None
    return float((np.mean(p[:,None]>n[None,:])+0.5*np.mean(p[:,None]==n[None,:])))
def fit_shift(d,y):
    """Constant shift b maximising accuracy of y*(d+b)>0 (atlas.paper_skaner.fit_shift); ties -> smallest |b|."""
    d=np.asarray(d,float);y=np.asarray(y,float);c=np.sort(-d);cand=np.concatenate([[c[0]-1],(c[:-1]+c[1:])/2,[c[-1]+1],[0.0]])
    a=np.array([np.mean(y*(d+b)>0) for b in cand]);ok=cand[a>=a.max()-1e-12];return float(ok[np.argmin(np.abs(ok))])
def fit_shift_bacc(d,y):
    d=np.asarray(d,float);y=np.asarray(y,float)
    if len(set(y))<2:return 0.0
    c=np.sort(-d);cand=np.concatenate([[c[0]-1],(c[:-1]+c[1:])/2,[c[-1]+1],[0.0]])
    def bacc(b):ok=y*(d+b)>0;return 0.5*(ok[y>0].mean()+ok[y<0].mean())
    a=np.array([bacc(b) for b in cand]);ok=cand[a>=a.max()-1e-12];return float(ok[np.argmin(np.abs(ok))])
def stats(d,y,b=0.0):
    d=np.asarray(d,float);y=np.asarray(y,float);ok=y*(d+b)>0
    pc={'pos':float(ok[y>0].mean()) if (y>0).any() else None,'neg':float(ok[y<0].mean()) if (y<0).any() else None}
    return dict(acc=float(ok.mean()),bacc=(0.5*(pc['pos']+pc['neg']) if None not in pc.values() else None),acc_by_class=pc)
def cv2(d,y,blocks,fitter=fit_shift):
    """2-fold by block: fit shift on half of the blocks, evaluate on the other half (both directions), pooled."""
    d=np.asarray(d,float);y=np.asarray(y,float);blocks=np.asarray(blocks);ub=sorted(set(blocks));h=len(ub)//2
    out=[]
    for A,B in [(ub[:h],ub[h:]),(ub[h:],ub[:h])]:
        f=np.isin(blocks,A);e=~f
        if f.sum()==0 or e.sum()==0 or len(set(y[f]))<2:continue
        b=fitter(d[f],y[f]);out.append((stats(d[e],y[e],b),e.sum()))
    if not out:return None
    n=sum(k for _,k in out);return dict(acc=sum(s['acc']*k for s,k in out)/n,bacc=sum(s['bacc']*k for s,k in out)/n)
def summarize_task(rows,variants):
    y=np.array([r['y'] for r in rows]);cls=np.array([r['cls'] for r in rows]);bl=[r['block'] for r in rows];tpl=np.array([r['tpl'] for r in rows])
    mb=np.array([r['base']['m'] for r in rows]);db=y*mb;cnt={str(c):int((cls==c).sum()) for c in sorted(set(cls))};n=len(rows)
    out=dict(n=n,class_counts=cnt,acc_const=max(cnt.values())/n,blocks=len(set(bl)),
             base=dict(**stats(db,y),auc=auc(db,y),mean_d=float(db.mean()),mean_m_by_class={c:float(mb[cls==c].mean()) for c in cnt},
                       shift_oracle=dict(b=fit_shift(db,y),**{k:v for k,v in stats(db,y,fit_shift(db,y)).items()}),shift_oracle_bacc=dict(b=fit_shift_bacc(db,y),**stats(db,y,fit_shift_bacc(db,y))),shift_cv2=cv2(db,y,bl)),
             act={},variants={})
    for k in rows[0]['act']:
        a=np.array([r['act'][k] for r in rows])
        out['act'][k]=dict(mean=float(a.mean()),sd=float(a.std()),by_class={c:dict(mean=float(a[cls==c].mean()),sd=float(a[cls==c].std()),min=float(a[cls==c].min()),max=float(a[cls==c].max())) for c in cnt},
                           by_template={t:float(a[tpl==t].mean()) for t in sorted(set(tpl))},frac_pos=float((a>0).mean()))
    for v in variants:
        if v=='base' or v not in rows[0]['var']:continue
        mv=np.array([r['var'][v]['m'] for r in rows]);mf=np.array([r['var'][v]['m_frozen'] for r in rows]);dr=np.array([r['var'][v]['direct'] for r in rows]);rv=np.array([r['var'][v]['rms'] for r in rows]);rb=np.array([r['base']['rms'] for r in rows])
        dt=mv-mb;df=mf-mb;dn=dt-df;di=df-dr;dv=y*mv;dd=dv-db   # dd = change of the oriented difference (constant for a pure bias neuron)
        def byc(x):return {c:float(x[cls==c].mean()) for c in cnt}
        def frac(x,tot):
            t=float(np.abs(tot).sum());return float(np.abs(x).sum()/t) if t>0 else None
        o=dict(delta_total=float(dt.mean()),delta_total_by_class=byc(dt),delta_direct_by_class=byc(dr),delta_indirect_by_class=byc(di),delta_norm_by_class=byc(dn),
               share_abs=dict(direct=frac(dr,dt),indirect=frac(di,dt),norm=frac(dn,dt)),  # sum|component| / sum|total| over rows
               rms_ratio_mean=float((rv/rb).mean()),
               shift_d=dict(mean=float(dd.mean()),sd=float(dd.std()),cv=float(dd.std()/max(abs(dd.mean()),1e-9)),by_class={c:dict(mean=float(dd[cls==c].mean()),sd=float(dd[cls==c].std())) for c in cnt},
                            by_template={t:float(dd[tpl==t].mean()) for t in sorted(set(tpl))},corr_with_base_d=float(np.corrcoef(dd,db)[0,1]) if dd.std()>0 and db.std()>0 else None),
               after=dict(**stats(dv,y),auc=auc(dv,y),acc_if_pure_shift=stats(db+dd.mean(),y)['acc'],bacc_if_pure_shift=stats(db+dd.mean(),y)['bacc'],
                          shift_oracle=stats(dv,y,fit_shift(dv,y)),shift_oracle_bacc=stats(dv,y,fit_shift_bacc(dv,y)),shift_cv2=cv2(dv,y,bl)),
               block_sign_frac=float(np.mean([np.sign(dt[np.array(bl)==b].mean())==np.sign(dt.mean()) for b in set(bl)])))
        if rows[0]['var'][v].get('act'):   # watched activations under this variant (chain test: does zeroing A change B's activation?)
            o['act_under']={k:dict(mean=float(np.mean([r['var'][v]['act'][k] for r in rows])),base_mean=out['act'][k]['mean'],
                                   by_class={c:float(np.mean([r['var'][v]['act'][k] for r in rows if r['cls']==c])) for c in cnt}) for k in rows[0]['var'][v]['act']}
        sub=np.array([bool(r.get('in_confirm96')) for r in rows])
        if sub.any() and sub.sum()<n:o['confirm96']=dict(n=int(sub.sum()),delta_total=float(dt[sub].mean()),by_class={c:float(dt[sub&(cls==c)].mean()) for c in cnt},acc_before=stats(db[sub],y[sub])['acc'],acc_after=stats(dv[sub],y[sub])['acc'])
        out['variants'][v]=o
    # additivity of combinations
    out['combos']={}
    for v in variants:
        if '+' in v and not v.startswith('ctrl') and v in out['variants']:
            parts=v.split('+')
            if all(p in out['variants'] for p in parts):
                mvp=np.array([r['var'][v]['m'] for r in rows]);ms=sum(np.array([r['var'][p]['m'] for r in rows])-mb for p in parts);dp=mvp-mb
                out['combos'][v]=dict(delta_joint=float(dp.mean()),sum_singles=float(ms.mean()),nonadd=float((dp-ms).mean()),nonadd_by_class={c:float((dp-ms)[cls==c].mean()) for c in cnt},
                                      joint_by_class={c:float(dp[cls==c].mean()) for c in cnt},sum_by_class={c:float(ms[cls==c].mean()) for c in cnt},
                                      acc_joint=stats(y*mvp,y)['acc'],bacc_joint=stats(y*mvp,y)['bacc'],auc_joint=auc(y*mvp,y))
    return out
def summary():
    S={}
    for f in sorted(OUT.glob('*.json')):
        if f.name in('summary.json','atp_by_act.json','weights_crossmodel.json'):continue
        r=json.load(open(f));m=r['meta']['model'];S[m]=dict(meta={k:v for k,v in r['meta'].items() if k not in('definitions',)},tasks={})
        for t,T in r['tasks'].items():
            if T.get('done'):S[m]['tasks'][t]=summarize_task(T['rows'],r['meta']['variants'])
    # confirm.json check (same 96 rows, same ablation): pipeline mean_delta vs ours
    for m,v in S.items():
        if m not in SPEC:continue
        cf=ROOT/'analysis'/'atlas'/SPEC[m]['atlas']/'confirm.json'
        if cf.exists() and 'yesno' in v['tasks']:
            c={nm(x['layer'],x['neuron']):x for x in json.load(open(cf)) if x['task']=='yesno'}
            v['confirm_check']={k:dict(pipeline=round(c[k]['mean_delta'],4),ours96=round(o['confirm96']['delta_total'],4),pipeline_by_class={a:round(b['mean_delta'],3) for a,b in c[k]['per_class'].items()},ours96_by_class={a:round(b,3) for a,b in o['confirm96']['by_class'].items()},
                                        pipeline_acc=(c[k]['acc_before'],c[k]['acc_after']),ours96_acc=(o['confirm96']['acc_before'],o['confirm96']['acc_after'])) for k,o in v['tasks']['yesno']['variants'].items() if k in c and 'confirm96' in o}
    json.dump(S,open(OUT/'summary.json','w'),indent=1);return S
# ---------------------------------------------------------------- (5) AtP vs ablation by |act| from existing files
def atp():
    base=ROOT/'analysis'/'atlas';rows=[];models=[]
    for d in sorted(base.iterdir()):
        if not (d/'confirm.json').exists() or not (d/'screen.npz').exists():continue
        try:
            cf=json.load(open(d/'confirm.json'));z=np.load(d/'screen.npz');keys=[str(k) for k in z['class_keys']];A=z['class_act'];cn=z['class_n']
        except Exception as e:print(d.name,'ERR',e);continue
        models.append(d.name)
        for e in cf:
            t,l,n=e['task'],e['layer'],e['neuron'];ci=[i for i,k in enumerate(keys) if k.startswith(t+'|')]
            if not ci or e.get('atp') is None:continue
            w=np.array([cn[i] for i in ci],float);a=np.array([A[i][l,n] for i in ci])
            rows.append(dict(model=d.name,pythia=d.name.startswith('pythia'),task=t,neuron=nm(l,n),atp=float(e['atp']),delta=float(e['mean_delta']),act_wmean=float((a*w).sum()/w.sum()),act_absmax=float(np.abs(a).max()),confirmed=bool(e.get('confirmed')),
                             per_class={c.split('|')[1]:dict(act=float(A[i][l,n]),delta=e['per_class'].get(c.split('|')[1],{}).get('mean_delta')) for c,i in zip([keys[i] for i in ci],ci)}))
    from scipy.stats import spearmanr
    def band(rs,lo,hi,key='act_absmax'):
        r=[x for x in rs if lo<=abs(x[key])<hi and abs(x['atp'])>0.05]
        if len(r)<3:return dict(n=len(r))
        a=np.array([x['atp'] for x in r]);dl=np.array([x['delta'] for x in r])
        return dict(n=len(r),sign_agree=float(np.mean(np.sign(a)==np.sign(dl))),median_ratio=float(np.median(np.abs(dl)/np.abs(a))),spearman=float(spearmanr(a,dl).correlation),
                    frac_ratio_in_0p5_2=float(np.mean((np.abs(dl)/np.abs(a)>=0.5)&(np.abs(dl)/np.abs(a)<=2))),
                    sign_agree_confirmed=float(np.mean([np.sign(x['atp'])==np.sign(x['delta']) for x in r if x['confirmed']])) if any(x['confirmed'] for x in r) else None)
    BANDS=[(0,5),(5,20),(20,60),(60,1e9)]
    out=dict(models=models,n_records=len(rows),bands_abs_max=[f'[{lo},{hi})' for lo,hi in BANDS],note='|atp|>0.05 only; act = class-mean activation on FIT (screen.npz class_act), absmax over classes / class-weighted mean',
             all={f'[{lo},{hi})':band(rows,lo,hi) for lo,hi in BANDS},main={f'[{lo},{hi})':band([x for x in rows if not x['pythia']],lo,hi) for lo,hi in BANDS},
             pythia={f'[{lo},{hi})':band([x for x in rows if x['pythia']],lo,hi) for lo,hi in BANDS},
             all_wmean={f'[{lo},{hi})':band(rows,lo,hi,'act_wmean') for lo,hi in BANDS},
             per_model={m:{f'[{lo},{hi})':band([x for x in rows if x['model']==m],lo,hi) for lo,hi in BANDS} for m in models if not m.startswith('pythia')},
             yesno_truefalse={f'[{lo},{hi})':band([x for x in rows if x['task'] in('yesno','truefalse')],lo,hi) for lo,hi in BANDS},
             other_tasks={f'[{lo},{hi})':band([x for x in rows if x['task'] not in('yesno','truefalse')],lo,hi) for lo,hi in BANDS},
             worst=[dict(model=x['model'],task=x['task'],neuron=x['neuron'],atp=round(x['atp'],3),delta=round(x['delta'],3),act=round(x['act_absmax'],1)) for x in sorted([x for x in rows if abs(x['atp'])>0.1],key=lambda x:-abs(x['atp']-x['delta']))[:15]],
             yesno_records=[dict(model=x['model'],neuron=x['neuron'],atp=round(x['atp'],3),delta=round(x['delta'],3),act_absmax=round(x['act_absmax'],1),per_class=x['per_class'],confirmed=x['confirmed']) for x in rows if x['task']=='yesno' and not x['pythia']],
             records=rows)
    json.dump(out,open(OUT/'atp_by_act.json','w'),indent=1)
    for k in('all','main','pythia','yesno_truefalse','other_tasks'):print(k,{b:{kk:(round(vv,3) if isinstance(vv,float) else vv) for kk,vv in v.items()} for b,v in out[k].items()})
    return out
# ---------------------------------------------------------------- weights (0 forwards): vocab-space write vectors across models
WSPEC=[('Qwen3-0.6B-Base','model',[(25,1665),(21,1341),(27,840),(25,1229)]),('Qwen3-0.6B-Instruct','models/Qwen3-0.6B-Instruct',[(25,1665),(21,1341),(27,840),(25,1229)]),
       ('Qwen3-1.7B-Base','models/Qwen3-1.7B-Base',[(22,310),(27,3484),(21,4935),(18,1632),(16,2653)]),
       ('Qwen2.5-0.5B','models/Qwen2.5-0.5B',[(20,4548),(22,1502),(23,1979),(23,2539)]),('Qwen2.5-0.5B-Instruct','models/Qwen2.5-0.5B-Instruct',[(20,4548),(22,1502),(23,1979),(23,2539)]),
       ('Qwen2.5-14B','models/Qwen2.5-14B',[(46,8225),(43,10074),(43,7386)]),('Qwen2.5-32B','models/Qwen2.5-32B',[(62,8225),(63,4829),(59,10074),(59,23898)])]
def weights(nvocab=151643):
    lowprio(2);tok=AutoTokenizer.from_pretrained(ROOT/'model',local_files_only=True)
    T={k:tok(k,add_special_tokens=False)['input_ids'][0] for k in(' Yes',' No',' yes',' no','Yes','No',' True',' False',' true',' false')}
    Z={};info={}
    for name,p,neurons in WSPEC:
        path=ROOT/p
        if not path.exists():print('missing',name);continue
        W=Weights(path);g=W.get('model.norm.weight');hk='lm_head.weight' if 'lm_head.weight' in W.keys else 'model.embed_tokens.weight';t0=time.time()
        cols={nm(l,n):W.column(f'model.layers.{l}.mlp.down_proj.weight',n) for l,n in neurons}
        gates={nm(l,n):W.rows(f'model.layers.{l}.mlp.gate_proj.weight',[n])[0] for l,n in neurons}
        M=torch.stack([g*c for c in cols.values()],1)    # (d, k)
        z=torch.zeros(nvocab,M.shape[1]);step=8192
        with safe_open(str(W.keys[hk]),'pt') as h:
            sl=h.get_slice(hk)
            for i in range(0,nvocab,step):z[i:i+step]=sl[i:min(i+step,nvocab)].float()@M
        for j,k in enumerate(cols):
            Z[f'{name}:{k}']=z[:,j].numpy();zz=z[:,j]
            o=torch.argsort(zz,descending=True)[:8];on=torch.argsort(zz)[:8]
            info[f'{name}:{k}']=dict(norm_down=float(cols[k].norm()),proj=dict(YesNo=float(zz[T[' Yes']]-zz[T[' No']]),yesno=float(zz[T[' yes']]-zz[T[' no']]),TrueFalse=float(zz[T[' True']]-zz[T[' False']])),
                                    z_sd=float(zz.std()),z_No=float(zz[T[' No']]),z_Yes=float(zz[T[' Yes']]),top_pos=[tok.decode([int(i)]) for i in o],top_neg=[tok.decode([int(i)]) for i in on])
        cn={f'{a}|{b}':float(torch.dot(cols[a],cols[b])/(cols[a].norm()*cols[b].norm())) for a,b in itertools.combinations(cols,2)}
        cg={f'{a}|{b}':float(torch.dot(gates[a],gates[b])/(gates[a].norm()*gates[b].norm())) for a,b in itertools.combinations(gates,2)}
        info[name+':pairs']=dict(cos_down=cn,cos_gate=cg)
        print(name,'done',f'{time.time()-t0:.0f}s',{k:round(v['proj']['YesNo'],2) for k,v in info.items() if k.startswith(name+':L')},flush=True)
    keys=list(Z);Zm=np.stack([Z[k] for k in keys]);Zc=Zm-Zm.mean(1,keepdims=True);C=(Zc@Zc.T)/np.outer(np.linalg.norm(Zc,axis=1),np.linalg.norm(Zc,axis=1))
    rng=np.random.default_rng(0);null=[]
    # null: cosine between centered z of random neurons from two different small models (same tokenizer)
    out=dict(tokens=T,nvocab=nvocab,neurons=info,cos_z_centered={a:{b:round(float(C[i,j]),3) for j,b in enumerate(keys)} for i,a in enumerate(keys)},
             note='z = (W_U[:nvocab] * final_norm_gain) @ w_down_n ; cos over the shared Qwen vocabulary after centering z (removes the common frequency direction)')
    json.dump(out,open(OUT/'weights_crossmodel.json','w'),indent=1);return out
if __name__=='__main__':
    a=sys.argv[1:]
    if not a or a[0]=='run':
        for m in (a[1:] or list(SPEC)):run(m)
        summary()
    elif a[0]=='smoke':run(a[1],smoke=a[2])
    elif a[0]=='pairs':
        for m in a[1:]:run(m,mode='pairs')
        summary()
    elif a[0]=='chat':
        for m in a[1:]:run(m,mode='chat')
    elif a[0]=='atp':atp()
    elif a[0]=='weights':weights()
    elif a[0]=='summary':summary()

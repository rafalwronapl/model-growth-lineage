"""Forward-only atlas for BIG models on CPU (layer streaming, one decoder layer in memory).

Pass 1 (screen, no gradients): for every MLP neuron (input of down_proj, last token) and task, accumulate
 - DLA  = mean over prompts of act * (w_down_n . (W_U[pos]-W_U[neg]) * final_norm_gain)  -> direct effect estimate
 - CON  = standardized class contrast |mean A - mean B| / sd(act on task) * ||w_down_n|| (07.11: raw contrast was biased to the last layer)  -> catches indirect
          neurons such as the attractor suppressor (L20N1423 type: incongruent vs congruent).
 Top-K by |DLA| and top-K by CON per task become candidates (dedup).
Pass 2 (ablation): zero each candidate (last token) on held-out prompts, all variants batched per layer
 from the first candidate layer on; n_ctrl random same-layer controls per task. Effect = mean margin change.
 confirmed = |effect| >= 0.25 and >= 10x max |control| and sign agreement >= 80% of prompts.
Tasks: attractor (The X beside the Ys -> is/are; classes incongruent/congruent), pronoun_so, yesno, capital
 (margin + blank mass), reflexive, sva_was.
Usage: python -m atlas.stream_atlas <model_dir_name> [K=4] [n_ctrl=5] [per_task=48] [tag=''] [split_mode=hash|random]
Output: analysis/atlas/stream_atlas/<model><tag>.json

Split (2026-11-08, FAZA 0): split_mode='hash' (default now) keeps tasks.split — screen rows come only from FIT blocks,
ablation rows only from TEST blocks (hash of (task, block)); the attractor task gets the same hash split on its noun
block. split_mode='random' reproduces the legacy behaviour of all runs before 2026-11-08 (Qwen2.5-0.5B/14B/32B.json):
a seeded random 48/48 cut of the pooled rows that IGNORED r['split'], so screen and ablation shared lexical blocks.
The output records split_mode and the FIT/TEST block sets per task.

Battery (2026-11-08 evening, NAPRAWY): 7th CLI arg / main(battery=2|3), default 2 = legacy rows (tasks v2, attractor on N2 x P2,
8 noun blocks). battery=3: tasks.build(version=3) (generate_v3/split_v3) and the attractor task on N2+NOUNS_V3 (32 noun blocks)
split by tasks.split_v3; with split_mode='hash' the per-task FIT/TEST cut is block round-robin (all TEST blocks represented).
The output records battery_version.
"""
import sys,json,time,itertools,os
from pathlib import Path
import numpy as np,torch
from safetensors import safe_open
from transformers import AutoConfig,AutoTokenizer
from transformers.models.qwen2 import modeling_qwen2 as Q
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from atlas.tasks import build,split as hash_split,split_v3,NOUNS_V3,_v3_order
from atlas.stream_redundancy import Shim,Weights
OUT=ROOT/'analysis'/'atlas'/'stream_atlas';OUT.mkdir(parents=True,exist_ok=True)
N2=[('carpenter','carpenters'),('plumber','plumbers'),('surgeon','surgeons'),('sailor','sailors'),('janitor','janitors'),('tailor','tailors'),('poet','poets'),('judge','judges')]
P2=[('fountain','fountains'),('bench','benches'),('statue','statues'),('fence','fences'),('cabin','cabins'),('hill','hills')]
CONTRAST={'attractor':('inc','cong'),'pronoun_so':('female','male'),'yesno':('yes','no'),'reflexive':('female','male'),'sva_was':('sg','pl'),'capital':None}
def attractor_rows(sh,battery=2):
    rows=[];is_,are=sh.token_id(' is'),sh.token_id(' are')
    for (s,p),(a,ap) in itertools.product(N2+(NOUNS_V3 if battery==3 else []),P2):
        for num in ('sg','pl'):
            subj=s if num=='sg' else p
            for kind,att in (('inc',ap if num=='sg' else a),('cong',a if num=='sg' else ap)):
                pos,neg=(is_,are) if num=='sg' else (are,is_)
                rows.append(dict(task='attractor',cls=kind,block=s,text=f'The {subj} beside the {att}',pos_id=pos,neg_id=neg))
    return rows
class Streamer:
    def __init__(s,path):
        s.cfg=AutoConfig.from_pretrained(path);s.cfg._attn_implementation='sdpa';s.W=Weights(path)
        s.emb=torch.nn.Embedding.from_pretrained(s.W.get('model.embed_tokens.weight'));s.rot=Q.Qwen2RotaryEmbedding(s.cfg)
        s.layer=Q.Qwen2DecoderLayer(s.cfg,0).eval();s.norm=Q.Qwen2RMSNorm(s.cfg.hidden_size,eps=s.cfg.rms_norm_eps)
        s.norm.weight.data=s.W.get('model.norm.weight')
        s.head=s.W.get('lm_head.weight') if 'lm_head.weight' in s.W.keys else s.W.get('model.embed_tokens.weight')
        s.L=s.cfg.num_hidden_layers;s.mode=None;s.cap=None;s.zero=[];s.cur=0
        s.layer.mlp.down_proj.register_forward_pre_hook(s._pre)
    def _pre(s,module,args):
        h=args[0]
        if s.mode=='capture':s.cap=h[:,-1].detach().clone()
        if s.zero:
            h=h.clone()
            for sl,z in s.zero:
                ns=z.get(s.cur)
                if ns:h[sl,-1][:,ns]=0
            return (h,)
    def step(s,x):
        pos=torch.arange(x.shape[1])[None].expand(x.shape[0],-1);out=s.layer(x,position_embeddings=s.rot(x,pos))
        return out[0] if isinstance(out,tuple) else out
def _rr(v,n,t):
    """Block round-robin take of n rows from an already shuffled list (v3)."""
    bl={}
    for r in v:bl.setdefault(r['block'],[]).append(r)
    order=sorted(bl,key=lambda b:_v3_order(t,b));out=[]
    for j in range(max((len(x) for x in bl.values()),default=0)):out+=[bl[b][j] for b in order if j<len(bl[b])]
    return out[:n]
def select_rows(rows,per_task,rng,split_mode='hash',battery=2):
    """FIT (screen) / TEST (ablation) rows per task. 'hash': by r['split'] (tasks.split), blocks disjoint.
    'random': legacy (pre 2026-11-08) random cut ignoring r['split']. Returns fit, test, per-task block info."""
    fit=[];test=[];info={}
    for t in CONTRAST:
        v=[r for r in rows if r['task']==t];rng.shuffle(v)
        if split_mode=='hash' and battery==3:f=_rr([r for r in v if r['split']=='FIT'],per_task,t);te=_rr([r for r in v if r['split']=='TEST'],per_task,t)
        elif split_mode=='hash':f=[r for r in v if r['split']=='FIT'][:per_task];te=[r for r in v if r['split']=='TEST'][:per_task]
        elif split_mode=='random':f=v[:per_task];te=v[per_task:2*per_task]
        else:raise ValueError(split_mode)
        fit+=f;test+=te;fb={r['block'] for r in f};tb={r['block'] for r in te}
        info[t]=dict(n_fit=len(f),n_test=len(te),fit_blocks=sorted(fb),test_blocks=sorted(tb),shared_blocks=sorted(fb&tb),test_rows_from_FIT_hash=sum(r['split']=='FIT' for r in te))
    return fit,test,info
def main(model,K='4',n_ctrl='5',per_task='48',tag='',split_mode='hash',battery='2'):
    K,n_ctrl,per_task,battery=int(K),int(n_ctrl),int(per_task),int(battery);torch.set_num_threads(int(os.environ.get('ATLAS_THREADS','4')));path=ROOT/'models'/model
    S=Streamer(path);tok=AutoTokenizer.from_pretrained(path);sh=Shim(tok);ff=S.cfg.intermediate_size
    rows=[r for r in build(sh,max_per_task=per_task*2,tasks=[t for t in CONTRAST if t!='attractor'],version=battery)]
    att=attractor_rows(sh,battery)
    if battery==3:
        sp=split_v3(att)
        for r in att:r['split']=sp[('attractor',r['block'])]
    else:
        for r in att:r['split']=hash_split(r['block'],'attractor')
    rows+=att
    for r in rows:r['ids']=sh.ids([r['text']])[0]
    rng=np.random.default_rng(11)
    fit,test,split_info=select_rows(rows,per_task,rng,split_mode,battery)
    print('split',split_mode,'battery',battery,{t:(v['n_fit'],v['n_test'],len(v['shared_blocks'])) for t,v in split_info.items()},flush=True)
    under=[i for tt,i in tok.get_vocab().items() if set(tok.convert_tokens_to_string([tt]).strip())=={'_'}]
    gain=S.norm.weight.data;Ud={}
    for r in fit+test:Ud.setdefault((r['pos_id'],r['neg_id']),(S.head[r['pos_id']]-S.head[r['neg_id']])*gain)
    # checkpoint (2026-11-08 evening): OUT/<model><tag>.partial.pt after every layer of pass 1 and every CK_EVERY layers of pass 2
    # (tmp -> os.replace); resume continues from the next layer; the signature guards against changed arguments.
    CK=OUT/f'{model}{tag}.partial.pt';sig=dict(model=model,K=K,n_ctrl=n_ctrl,per_task=per_task,split_mode=split_mode,battery=battery,n_fit=len(fit),n_test=len(test));CK_EVERY=4;CHUNK_ROWS=int(__import__('os').environ.get('STREAM_CHUNK_ROWS','96'))
    st=None
    if CK.exists():
        try:
            st=torch.load(CK,weights_only=False)
            if st.get('sig')!=sig:print('partial signature mismatch, starting over',flush=True);st=None
            else:print('resume',st['stage'],'after layer',st['l'],flush=True)
        except Exception as e:print('partial unreadable, starting over',e,flush=True);st=None
    def save(d):
        tmp=CK.with_suffix('.tmp');torch.save(dict(d,sig=sig),tmp);os.replace(tmp,CK)
    # ---------- pass 1: screen
    t0=time.time();groups={}
    for i,r in enumerate(fit):groups.setdefault((r['task'],len(r['ids'])),[]).append(i)
    H={g:S.emb(torch.tensor([fit[i]['ids'] for i in idx])) for g,idx in groups.items()}
    DLA={t:np.zeros((S.L,ff)) for t in CONTRAST};CA={};CN={};SQ={};S1={};SN={};WN={};l1=0
    if st and st['stage']=='pass1':H,DLA,CA,CN,SQ,S1,SN,WN=(st[k] for k in ('H','DLA','CA','CN','SQ','S1','SN','WN'));l1=st['l']+1
    elif st:l1=S.L   # pass 1 finished earlier
    with torch.inference_mode():
        for l in range(l1,S.L):
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l;Wd=S.layer.mlp.down_proj.weight  # (d, ff)
            wn=Wd.norm(dim=0);WN[l]=wn.double().numpy()
            for g,idx in groups.items():
                S.mode='capture';H[g]=S.step(H[g]);S.mode=None;a=S.cap        # (n, ff)
                t=g[0];U=torch.stack([Ud[(fit[i]['pos_id'],fit[i]['neg_id'])] for i in idx])  # (n,d)
                proj=U@Wd                                                     # (n, ff) = w_down_n . u
                # NOTE 10.11: DLA here is NOT divided by the final RMS (unknown in pass 1); values are in raw units (~x rms_final, e.g. ~16 in 14B).
                # Rankings within a task are approximately right; do not compare DLA magnitudes with ablation effects without dividing by rms_final.
                DLA[t][l]+=(a*proj).sum(0).double().numpy()
                for j,i in enumerate(idx):
                    k=(t,fit[i]['cls'],l);CA[k]=CA.get(k,0)+a[j].double().numpy();CN[k]=CN.get(k,0)+1
                    k2=(t,l);SQ[k2]=SQ.get(k2,0)+(a[j].double().numpy())**2;S1[k2]=S1.get(k2,0)+a[j].double().numpy();SN[k2]=SN.get(k2,0)+1
                if l==S.L-1:pass
            save(dict(stage='pass1',l=l,H=H,DLA=DLA,CA=CA,CN=CN,SQ=SQ,S1=S1,SN=SN,WN=WN))
            if l%8==0:print('screen layer',l,f'{time.time()-t0:.0f}s',flush=True)
    cand={}
    if st and st['stage']=='pass2':cand=st['cand'];rng.bit_generator.state=st['rng1']
    for t,pair in ([] if cand else CONTRAST.items()):
        n=sum(1 for r in fit if r['task']==t);d=DLA[t]/max(n,1);c=set()
        for k in np.argsort(-np.abs(d).ravel())[:K]:c.add(('dla',int(k//ff),int(k%ff),float(d.ravel()[k])))
        if pair:
            con=np.stack([np.abs(CA[(t,pair[0],l)]/CN[(t,pair[0],l)]-CA[(t,pair[1],l)]/CN[(t,pair[1],l)])/np.sqrt(np.maximum(SQ[(t,l)]/SN[(t,l)]-(S1[(t,l)]/SN[(t,l)])**2,0)+1e-6)*WN[l] for l in range(S.L)]) if all((t,p,0) in CA for p in pair) else None
            if con is not None:
                for k in np.argsort(-con.ravel())[:K]:c.add(('con',int(k//ff),int(k%ff),float(con.ravel()[k])))
        cand[t]=sorted(c,key=lambda x:x[1])
        print('cand',t,[(s,f'L{l}N{n}',round(v,2)) for s,l,n,v in cand[t]],flush=True)
    # ---------- pass 2: ablation on test
    if not (st and st['stage']=='pass2'):st=dict(stage='pass2',l=-1,cand=cand,rng1=rng.bit_generator.state)
    rng.bit_generator.state=st['rng1'];V=[]
    for t,cs in cand.items():
        for s_,l,n,v in cs:V.append((t,f'L{l}N{n}|{s_}',{l:[n]}))
        for k in range(n_ctrl):
            l=int(np.median([c[1] for c in cs]));V.append((t,f'ctrl{k}|L{l}',{l:[int(rng.integers(ff))]}))
    L0=min(l for _,_,z in V for l in z);tg={}
    for i,r in enumerate(test):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    H={g:S.emb(torch.tensor([test[i]['ids'] for i in idx])) for g,idx in tg.items()};VS={};l2=0
    if 'H' in st:H,VS,l2=st['H'],st['VS'],st['l']+1
    else:save(st)
    with torch.inference_mode():
        for l in range(l2,S.L):
            S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l
            for g,idx in tg.items():
                x=H[g]
                if l==L0:
                    VS[g]=[vi for vi,(t,_,_) in enumerate(V) if t==g[0]];x=torch.cat([x]*(1+len(VS[g])),0)
                S.zero=[];P=len(idx);Z=[((j+1),V[vi][2]) for j,vi in enumerate(VS[g])] if l>=L0 else []
                nb=x.shape[0]//P;CB=max(1,int(CHUNK_ROWS//max(P,1)));outs=[]   # 09.11: chunk variant blocks (32B MLP intermediates OOM -> access violation)
                for a in range(0,nb,CB):
                    S.zero=[(slice((j-a)*P,(j-a+1)*P),z) for j,z in Z if a<=j<a+CB];outs.append(S.step(x[a*P:min(nb,a+CB)*P]))
                H[g]=torch.cat(outs,0) if len(outs)>1 else outs[0];S.zero=[];del outs
            if l%CK_EVERY==CK_EVERY-1 or l==S.L-1:save(dict(st,l=l,H=H,VS=VS))
            if l%8==0:print('ablate layer',l,f'{time.time()-t0:.0f}s',flush=True)
        res={}
        for g,idx in tg.items():
            h=S.norm(H[g][:,-1]);lp=torch.log_softmax(h@S.head.T,-1);P=len(idx)
            pid=torch.tensor([test[i]['pos_id'] for i in idx]);nid=torch.tensor([test[i]['neg_id'] for i in idx])
            for j,vi in enumerate([None]+VS[g]):
                s=lp[j*P:(j+1)*P];m=(s.gather(1,pid[:,None])-s.gather(1,nid[:,None]))[:,0]
                key=(g[0],'base' if vi is None else V[vi][1]);d=res.setdefault(key,dict(m=[],blank=[],cls=[]))
                d['m']+=m.tolist();d['blank']+=s[:,under].exp().sum(1).tolist();d['cls']+=[test[i]['cls'] for i in idx]
    out={}
    for t in CONTRAST:
        b=np.array(res[(t,'base')]['m']);cls=res[(t,'base')]['cls']
        ctrl=[np.mean(np.array(res[(t,k)]['m'])-b) for (tt,k) in res if tt==t and k.startswith('ctrl')]
        cm=max([abs(c) for c in ctrl],default=0)
        for (tt,k),d in res.items():
            if tt!=t or k=='base' or k.startswith('ctrl'):continue
            dd=np.array(d['m'])-b;by={}
            for c,v in zip(cls,dd):by.setdefault(c,[]).append(v)
            eff=float(dd.mean());agree=float(np.mean(np.sign(dd)==np.sign(eff)))
            out[f'{t}|{k}']=dict(task=t,effect=eff,by_class={c:float(np.mean(v)) for c,v in by.items()},sign_agree=agree,ctrl_max=float(cm),
                blank_before=float(np.mean(res[(t,'base')]['blank'])),blank_after=float(np.mean(d['blank'])),
                confirmed=bool((abs(eff)>=0.25 and abs(eff)>=10*cm and agree>=0.8) or max(abs(np.mean(v)) for v in by.values())>=max(0.25,10*cm)))
            print(t,k,{a:(round(v,3) if isinstance(v,float) else v) for a,v in out[f'{t}|{k}'].items() if a not in('task',)},flush=True)
    json.dump(dict(model=model,candidates={t:[(s,f'L{l}N{n}',v) for s,l,n,v in c] for t,c in cand.items()},results=out,seconds=time.time()-t0,
                   split_mode=split_mode,battery_version=battery,split_info=split_info,K=K,n_ctrl=n_ctrl,per_task=per_task),open(OUT/f'{model}{tag}.json','w'),indent=1)
    CK.unlink(missing_ok=True)
if __name__=='__main__':main(*sys.argv[1:])

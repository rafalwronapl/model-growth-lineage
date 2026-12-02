"""stream_qwen35.py -- strumieniowe (warstwa po warstwie, CPU) liczenie Qwen3.5 (qwen3_5_text): 9B-Base, 27B.

Architektura (transformers 5.5.4, models/qwen3_5/modeling_qwen3_5.py): config.layer_types, co 4. warstwa
'full_attention' (Qwen3_5Attention: q_proj daje q+gate, q_norm/k_norm, czesciowe RoPE 0.25 z mRoPE -- dla tekstu
3 osie pozycji sa identyczne, wynik sigmoid(gate)*attn), pozostale 'linear_attention' (Qwen3_5GatedDeltaNet:
in_proj_qkv/z/b/a, causal conv1d, A_log, dt_bias, RMSNormGated, out_proj). RMSNorm w stylu (1+w).

Stream35 uzywa ORYGINALNYCH modulow HF (po jednym Qwen3_5DecoderLayer na typ), do ktorych kopiuje wagi danej
warstwy -> zgodnosc numeryczna z HF z konstrukcji; wlasny jest tylko obieg (embed -> warstwy -> norm -> lm_head).
  (a) load(l): wagi warstwy l z safetensors, zbior kluczy SCISLY (== state_dict modulu danego typu)
  (b) forward pelnej sekwencji (prefill, bez KV-cache / stanu rekurencyjnego), batch=1, bez paddingu
  (c) hak: zerowanie neuronu MLP (wejscie down_proj) na ostatniej pozycji + odczyt jego aktywacji (przed zerowaniem)
  (d) koncowa norma + lm_head -> logity ostatniej pozycji (lm_head czytany paczkami wierszy, bez 5 GB w RAM)
Embedding: czytane tylko wiersze tokenow (get_slice). Prefiks kluczy wykrywany: 'model.language_model.' / 'model.'.
NIE obsluguje: KV-cache/generacji, paddingu/maski, wizji, MTP (klucze mtp.* ignorowane), fla/causal_conv1d
(uzywany torchowy fallback HF -- wolniejszy, ale ten sam co w HF bez tych pakietow).
Selftest (bez prawdziwych wag): python -m atlas.stream_qwen35 --selftest   (priorytet Idle, 1-2 watki).
Dopisane 2026-11-16 (I35): S.zero / S.mode='capture' w haku, step() na batchu, run_variants() = wiele wariantow na jednej
zaladowanej warstwie z checkpointem po warstwie, wznawianiem, podzialem na przebiegi (limit RAM) i Pause (guard RAM);
SAStreamer + install() = adapter do atlas.stream_atlas.main (atlas rodzica 9B). Selftest: --selftest-variants.
Dokumentacja: docs/STREAM_QWEN35_2026-11-16.md
"""
import sys,os,json
from pathlib import Path
import torch
from transformers.models.qwen3_5 import modeling_qwen3_5 as M
from safetensors import safe_open

def idle_priority():
    try:
        import psutil;p=psutil.Process()
        p.nice(psutil.IDLE_PRIORITY_CLASS if os.name=='nt' else 19)
    except Exception as e:print('priority not set:',e)

class Weights:
    """Leniwy indeks safetensors; get() -> float32; rows() -> wybrane wiersze; blocks() -> paczki wierszy."""
    def __init__(s,path=None,sd=None):
        s.sd=sd;s.keys={}
        if sd is not None:s.keys={k:None for k in sd}
        else:
            for f in sorted(Path(path).glob('*.safetensors')):
                with safe_open(str(f),'pt') as h:
                    for k in h.keys():s.keys[k]=f
    def get(s,k):
        if s.sd is not None:return s.sd[k].float().clone()
        with safe_open(str(s.keys[k]),'pt') as h:return h.get_tensor(k).float()
    def shape(s,k):
        if s.sd is not None:return tuple(s.sd[k].shape)
        with safe_open(str(s.keys[k]),'pt') as h:return tuple(h.get_slice(k).get_shape())
    def rows(s,k,idx):
        if s.sd is not None:return s.sd[k][idx].float()
        with safe_open(str(s.keys[k]),'pt') as h:
            sl=h.get_slice(k);return torch.stack([sl[i:i+1][0] for i in idx.tolist()]).float()
    def blocks(s,k,bs=16384):
        n=s.shape(k)[0]
        for a in range(0,n,bs):
            if s.sd is not None:yield a,s.sd[k][a:a+bs].float()
            else:
                with safe_open(str(s.keys[k]),'pt') as h:yield a,h.get_slice(k)[a:a+bs].float()

class Stream35:
    def __init__(s,path=None,cfg=None,W=None):
        from transformers import AutoConfig
        if cfg is None:
            cfg=AutoConfig.from_pretrained(path);cfg=getattr(cfg,'text_config',cfg)
        assert cfg.model_type=='qwen3_5_text',cfg.model_type
        cfg._attn_implementation='sdpa';s.cfg=cfg
        s.W=W if W is not None else Weights(path)
        lt=cfg.layer_types;s.types=lt;s.L=cfg.num_hidden_layers
        s.mod={t:M.Qwen3_5DecoderLayer(cfg,lt.index(t)).eval() for t in set(lt)}
        s.names={t:list(m.state_dict()) for t,m in s.mod.items()}
        s.rot=M.Qwen3_5TextRotaryEmbedding(cfg)
        pre=[p for p in ('model.language_model.','model.') if p+'layers.0.input_layernorm.weight' in s.W.keys]
        assert pre,'no layer prefix found';s.pre=pre[0]
        s.hkey='lm_head.weight' if 'lm_head.weight' in s.W.keys else s.pre+'embed_tokens.weight'
        s.cur=-1;s.hook=None;s.zero=[];s.mode=None;s.cap=None
        for m in s.mod.values():m.mlp.down_proj.register_forward_pre_hook(s._down)
    def _down(s,mod,inp):
        x=inp[0];h=s.hook;ch=False
        if s.mode=='capture':s.cap=x[:,-1].detach().clone()          # tryb stream_atlas: aktywacje (B, ff) ostatniej pozycji
        if h is not None and h['layer']==s.cur:
            h['act']=x[0,-1,h['neuron']].detach().clone()
            if h.get('zero',True):x=x.clone();ch=True;x[0,-1,h['neuron']]=0
        if s.zero:                                                    # tryb wariantow: [(slice wierszy batcha, {warstwa:[neurony]})]
            for sl,z in s.zero:
                ns=z.get(s.cur)
                if ns:
                    if not ch:x=x.clone();ch=True
                    x[sl,-1][:,ns]=0
        return (x,) if ch else None
    def load(s,l):
        t=s.types[l];m=s.mod[t];sd=m.state_dict();p=f'{s.pre}layers.{l}.'
        ck={k[len(p):] for k in s.W.keys if k.startswith(p)}
        assert ck==set(s.names[t]),('qwen3_5 layer key mismatch',l,t,sorted(ck^set(s.names[t])))
        with torch.no_grad():
            for k in s.names[t]:
                w=s.W.get(p+k);assert w.shape==sd[k].shape,(l,k,w.shape,sd[k].shape);sd[k].copy_(w);del w
        s.cur=l;return m
    @torch.no_grad()
    def embed(s,ids):
        return s.W.rows(s.pre+'embed_tokens.weight',ids.view(-1))[None]
    @torch.no_grad()
    def run(s,ids,hook=None,layers=None):
        """ids: 1D LongTensor. hook: dict(layer=l, neuron=n[, zero=True]) -> po biegu hook['act'].
        Zwraca (logity ostatniej pozycji [V], hidden ostatniej pozycji po norm)."""
        s.hook=hook;ids=torch.as_tensor(ids).view(-1);T=ids.numel()
        x=s.embed(ids);pos=torch.arange(T).view(1,1,-1).expand(3,1,-1)
        pe=s.rot(x,pos)
        for l in (layers if layers is not None else range(s.L)):
            m=s.load(l);x=m(x,position_embeddings=pe,attention_mask=None,position_ids=None,past_key_values=None)
        s.hook=None;return s.head(x[0,-1])
    @torch.no_grad()
    def step(s,x):
        """jedna (juz zaladowana: load(l)) warstwa na batchu x (B,T,d) bez paddingu; pozycje 0..T-1 (3 osie mRoPE rowne)."""
        B,T=x.shape[:2];pos=torch.arange(T).view(1,1,-1).expand(3,B,-1);pe=s.rot(x,pos)
        return s.mod[s.types[s.cur]](x,position_embeddings=pe,attention_mask=None,position_ids=None,past_key_values=None)
    @torch.no_grad()
    def final_norm(s,v):
        g=s.W.get(s.pre+'norm.weight');v=v.float();return v*torch.rsqrt(v.pow(2).mean(-1,keepdim=True)+s.cfg.rms_norm_eps)*(1.0+g)
    @torch.no_grad()
    def head(s,xl):
        g=s.W.get(s.pre+'norm.weight');v=xl.float();v=v*torch.rsqrt(v.pow(2).mean(-1,keepdim=True)+s.cfg.rms_norm_eps)*(1.0+g)
        out=torch.empty(s.W.shape(s.hkey)[0])
        for a,B in s.W.blocks(s.hkey):out[a:a+B.shape[0]]=B@v
        return out,v

# ------------------------------------------------------------------ tryb wielu wariantow (dopisany 2026-11-16, test I35)
class Pause(Exception):
    """Zgloszona przez run_variants, gdy guard(l) kaze przerwac: checkpoint JEST zapisany, proces powinien sie zakonczyc
    (zwolnic pamiec) i zostac wznowiony przez orkiestratora po wait_ram (pauza, nie kill)."""
def _plan_passes(V,tg,d,max_h_gb):
    """Dzieli warianty na przebiegi tak, by szacowany rozmiar stanu H (fp32, wszystkie grupy + baza) miescil sie w max_h_gb."""
    if not max_h_gb:return [list(range(len(V)))]
    per={}   # bajty stanu jednego wariantu zadania t
    for g,idx in tg.items():per[g[0]]=per.get(g[0],0)+len(idx)*g[1]*d*4
    base=sum(per.values());cap=max_h_gb*2**30-base;out=[[]];acc=0
    for vi,(t,_,_) in enumerate(V):
        c=per.get(t,0)
        if out[-1] and acc+c>cap:out.append([]);acc=0
        out[-1].append(vi);acc+=c
    return out
@torch.no_grad()
def run_variants(S,rows,V,ck=None,sig=None,chunk_rows=96,ck_every=1,max_h_gb=None,guard=None,stop_after=None,log=print):
    """Wiele wariantow ablacji naraz na JEDNEJ zaladowanej warstwie (wzor: stream_atlas pass 2 / heavy_I3_test.ablate).
    rows: [dict(task, ids, pos_id, neg_id)]; V: [(task, label, {warstwa: [neurony]})] -- zero wejscia down_proj na ostatnim
    tokenie, w wierszach zadania `task`; wiele warstw/neuronow w jednym wariancie = ablacja laczna.
    Wiersze grupowane po (task, dlugosc) -> bez paddingu. Do warstwy L0 (najnizsza warstwa ablacji przebiegu) liczona tylko baza,
    na L0 stan powielany (1+n_wariantow). Zwraca {(task, label): {indeks_wiersza: margines}}, margines = logit(pos)-logit(neg)
    ostatniej pozycji (= roznica log p, bo log-softmax sie skraca), plus (task,'base').
    ck: sciezka checkpointu (.pt), zapis atomowy co ck_every warstw (domyslnie po kazdej); sig: podpis (zmiana -> start od nowa).
    max_h_gb: limit stanu -> kilka przebiegow po warstwach (wiecej odczytow dysku, mniej RAM).
    guard(l)->True: zapis checkpointu i Pause (wznowienie od nastepnej warstwy). stop_after: (pass, l) -- symulacja przerwania (selftest)."""
    tg={}
    for i,r in enumerate(rows):tg.setdefault((r['task'],len(r['ids'])),[]).append(i)
    d=S.cfg.hidden_size;passes=_plan_passes(V,tg,d,max_h_gb);res={};p0=0;l0=0;H=None
    if ck is not None and Path(ck).exists():
        try:
            st=torch.load(ck,weights_only=False)
            if st.get('sig')==sig and st.get('n_passes')==len(passes):
                res=st['res'];p0=st['pass'];H=st['H'];l0=st['l']+1
                log(f'run_variants: wznowienie przebieg {p0} od warstwy {l0}')
            else:log('run_variants: podpis checkpointu inny -> od nowa')
        except Exception as e:log('run_variants: checkpoint nieczytelny -> od nowa',repr(e))
    def save(pi,l,H):
        if ck is None:return
        tmp=Path(str(ck)+'.tmp');torch.save({'sig':sig,'n_passes':len(passes),'res':res,'pass':pi,'l':l,'H':H},tmp);os.replace(tmp,ck)
    Ud={}
    def U(pid,nid):
        if (pid,nid) not in Ud:
            w=S.W.rows(S.hkey,torch.tensor([pid,nid]));Ud[(pid,nid)]=w[0]-w[1]
        return Ud[(pid,nid)]
    for pi in range(p0,len(passes)):
        VP=[V[i] for i in passes[pi]]
        L0=min([l for _,_,z in VP for l in z] or [S.L])
        VS={g:[j for j,(t,_,_) in enumerate(VP) if t==g[0]] for g in tg}
        if H is None:
            H={g:S.embed(torch.tensor([rows[i]['ids'] for i in idx]).view(-1)).view(len(idx),g[1],d) for g,idx in tg.items()};lstart=0
        else:lstart=l0
        for l in range(lstart,S.L):
            S.load(l)
            for g,idx in tg.items():
                x=H[g];P=len(idx)
                if l==L0:x=torch.cat([x]*(1+len(VS[g])),0)
                Z=[(j+1,VP[vi][2]) for j,vi in enumerate(VS[g])] if l>=L0 else []
                nb=x.shape[0]//P;CB=max(1,int(chunk_rows//max(P,1)));outs=[]
                for a in range(0,nb,CB):
                    S.zero=[(slice((j-a)*P,(j-a+1)*P),z) for j,z in Z if a<=j<a+CB];outs.append(S.step(x[a*P:min(nb,a+CB)*P]))
                S.zero=[];H[g]=torch.cat(outs,0) if len(outs)>1 else outs[0];del outs,x
            last=l==S.L-1
            if not last and (l%ck_every==ck_every-1):save(pi,l,H)
            if stop_after is not None and (pi,l)==tuple(stop_after) and not last:save(pi,l,H);raise Pause(f'stop_after {stop_after}')
            if guard is not None and not last and guard(l):save(pi,l,H);raise Pause(f'guard at pass {pi} layer {l}')
            if l%8==0:log(f'run_variants: przebieg {pi+1}/{len(passes)} warstwa {l}/{S.L}')
        for g,idx in tg.items():
            v=S.final_norm(H[g][:,-1]);P=len(idx);Uq=torch.stack([U(rows[i]['pos_id'],rows[i]['neg_id']) for i in idx])
            nrep=v.shape[0]//P
            for j,vi in enumerate(([None]+VS[g])[:nrep]):
                key=(g[0],'base' if vi is None else VP[vi][1])
                if vi is None and key in res and all(i in res[key] for i in idx):continue   # baza z pierwszego przebiegu (identyczna w kazdym)
                m=(v[j*P:(j+1)*P]*Uq).sum(-1);dd=res.setdefault(key,{})
                for i,x in zip(idx,m.tolist()):dd[i]=x
        H=None
        if pi+1<len(passes):save(pi+1,-1,None)
    if ck is not None:Path(ck).unlink(missing_ok=True)
    S.zero=[];return res
class _LazyEmb:
    def __init__(s,S):s.S=S
    def __call__(s,ids):
        ids=torch.as_tensor(ids);return s.S.embed(ids.reshape(-1)).view(*ids.shape,-1)
class _Norm35(torch.nn.Module):
    """koncowa norma Qwen3.5 dla stream_atlas: weight = efektywne wzmocnienie (1+w), forward = rms * weight."""
    def __init__(s,g,eps):
        super().__init__();s.weight=torch.nn.Parameter(1.0+g,requires_grad=False);s.eps=eps
    def forward(s,x):x=x.float();return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+s.eps)*s.weight
class _SAW:
    """W dla stream_atlas: layer_sd(l) laduje warstwe l do modulu jej typu (sciscly zbior kluczy w Stream35.load) i zwraca {}."""
    def __init__(s,st):s.st=st;s.keys=st.S.W.keys
    def layer_sd(s,l):s.st.S.load(l);return {}
    def get(s,k):return s.st.S.W.get(k)
class SAStreamer:
    """Adapter Stream35 -> interfejs atlas.stream_atlas.Streamer (emb, layer, norm, head, step, mode/cap/zero/cur, W.layer_sd).
    stream_atlas.main wola S.layer.load_state_dict(S.W.layer_sd(l),strict=False): layer_sd laduje wagi (z kontrola kluczy),
    load_state_dict({}) jest pusty. head = pelny lm_head fp32 (9B: 248320x4096x4 B ~ 4 GB) -- wymagany przez stream_atlas."""
    def __init__(s,path):
        s.S=Stream35(path);s.cfg=s.S.cfg;s.W=_SAW(s);s.L=s.S.L
        s.emb=_LazyEmb(s.S);s.norm=_Norm35(s.S.W.get(s.S.pre+'norm.weight'),s.cfg.rms_norm_eps)
        s.head=s.S.W.get(s.S.hkey)
    layer=property(lambda s:s.S.mod[s.S.types[max(s.S.cur,0)]])
    cur=property(lambda s:s.S.cur,lambda s,v:setattr(s.S,'cur',v))
    mode=property(lambda s:s.S.mode,lambda s,v:setattr(s.S,'mode',v))
    cap=property(lambda s:s.S.cap,lambda s,v:setattr(s.S,'cap',v))
    zero=property(lambda s:s.S.zero,lambda s,v:setattr(s.S,'zero',v))
    def step(s,x):return s.S.step(x)
def install():
    """podmienia atlas.stream_atlas.Streamer na SAStreamer (w procesie; stream_atlas.py bez zmian, jak stream_atlas_q3.install)."""
    from atlas import stream_atlas as SA
    SA.Streamer=SAStreamer;return SA

def selftest_variants():
    """Zgodnosc trybu wielu wariantow z trybem pojedynczym (Stream35.run z hakiem) na losowym malym modelu; wznowienie
    po przerwaniu (stop_after) i podzial na przebiegi (max_h_gb) daja te same marginesy; ablacja laczna = hak na 2 neuronach."""
    idle_priority();torch.set_num_threads(2);torch.manual_seed(1)
    S,hf,cfg,sd=_tiny()
    g=torch.Generator().manual_seed(3)
    rows=[]
    for t,T,n in (('a',7,3),('a',9,2),('b',6,4)):
        for _ in range(n):
            ids=torch.randint(0,cfg.vocab_size,(T,),generator=g).tolist();p,q=torch.randint(0,cfg.vocab_size,(2,),generator=g).tolist()
            rows.append(dict(task=t,ids=ids,pos_id=p,neg_id=q if q!=p else (p+1)%cfg.vocab_size))
    V=[('a','L1N5',{1:[5]}),('a','L3N7',{3:[7]}),('b','L1N5',{1:[5]}),('b','L2N9',{2:[9]}),('a','joint',{1:[5],3:[7,11]}),('b','L0N2',{0:[2]})]
    def single(r,z):
        # tryb pojedynczy: zero przez S.zero na batchu 1 w pelnym biegu run() (dla jednego neuronu = hook=dict(...))
        if z is not None and len(z)==1 and len(next(iter(z.values())))==1:
            (l,ns),=z.items();lg,_=S.run(torch.tensor(r['ids']),hook=dict(layer=l,neuron=ns[0]))
        else:
            S.zero=[(slice(0,1),z)] if z else [];lg,_=S.run(torch.tensor(r['ids']));S.zero=[]
        return float(lg[r['pos_id']]-lg[r['neg_id']])
    ref={}
    for i,r in enumerate(rows):
        ref[(r['task'],'base',i)]=single(r,None)
        for t,lab,z in V:
            if t==r['task']:ref[(t,lab,i)]=single(r,z)
    def cmp(R):
        return max(abs(R[(t,lab)][i]-v) for (t,lab,i),v in ref.items())
    res={}
    R=run_variants(S,rows,V,chunk_rows=3,log=lambda *a:None);res['batched_vs_single_maxdiff']=cmp(R)
    eff=max(abs(R[('a','L1N5')][i]-R[('a','base')][i]) for i in R[('a','base')]);res['ablation_effect_max']=eff
    ck=Path(os.environ.get('TEMP','.'))/'stream35_selftest_ck.pt';ck.unlink(missing_ok=True)
    try:run_variants(S,rows,V,ck=ck,sig='x',stop_after=(0,1),log=lambda *a:None);res['stop_raised']=False
    except Pause:res['stop_raised']=True
    res['ck_exists_after_stop']=ck.exists()
    R2=run_variants(S,rows,V,ck=ck,sig='x',log=lambda *a:None);res['resume_vs_single_maxdiff']=cmp(R2);res['ck_removed']=not ck.exists()
    tiny=1e-9   # wymusza przebieg na wariant
    try:run_variants(S,rows,V,ck=ck,sig='y',max_h_gb=tiny,stop_after=(2,2),log=lambda *a:None)
    except Pause:pass
    R3=run_variants(S,rows,V,ck=ck,sig='y',max_h_gb=tiny,log=lambda *a:None);res['passes_resume_vs_single_maxdiff']=cmp(R3)
    res['n_passes_tiny']=len(_plan_passes(V,{('a',7):[0]},cfg.hidden_size,tiny))
    calls=[]
    try:run_variants(S,rows,V,ck=ck,sig='z',guard=lambda l:(calls.append(l) or l==2),log=lambda *a:None);res['guard_pause']=False
    except Pause:res['guard_pause']=True
    R4=run_variants(S,rows,V,ck=ck,sig='z',log=lambda *a:None);res['guard_resume_vs_single_maxdiff']=cmp(R4)
    # adapter stream_atlas: step/emb/norm/head zgodne z HF
    A=SAStreamer.__new__(SAStreamer);A.S=S;A.cfg=cfg;A.W=_SAW(A);A.L=S.L;A.emb=_LazyEmb(S);A.norm=_Norm35(S.W.get(S.pre+'norm.weight'),cfg.rms_norm_eps);A.head=S.W.get(S.hkey)
    ids=torch.tensor([rows[0]['ids'],rows[1]['ids'],rows[2]['ids']]);h=A.emb(ids);A.mode='capture';caps=[]
    for l in range(A.L):A.layer.load_state_dict(A.W.layer_sd(l),strict=False);A.cur=l;h=A.step(h);caps.append(A.cap)
    A.mode=None;lg=A.norm(h[:,-1])@A.head.T
    with torch.no_grad():refl=hf(ids).logits[:,-1]
    res['sa_adapter_logits_maxdiff']=float((lg-refl).abs().max());res['sa_capture_shape']=list(caps[0].shape)
    tol=1e-4
    ok=all(res[k]<tol for k in res if k.endswith('maxdiff')) and res['ablation_effect_max']>1e-4 and res['stop_raised'] and res['ck_exists_after_stop'] \
        and res['ck_removed'] and res['guard_pause'] and res['n_passes_tiny']>1
    res['PASS']=bool(ok);res['tol']=tol
    out=Path(__file__).resolve().parents[1]/'analysis'/'atlas'/'stream_qwen35_selftest_variants.json'
    out.write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1));return ok

def tiny_config(n_layers=4,hidden=64,ff=96,vocab=97):
    """maly losowy Qwen3_5TextConfig (selftesty): co 4. warstwa full_attention jak w 9B/27B (indeksy 3,7,...)."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    lt=['full_attention' if i%4==3 else 'linear_attention' for i in range(n_layers)]
    cfg=Qwen3_5TextConfig(vocab_size=vocab,hidden_size=hidden,intermediate_size=ff,num_hidden_layers=n_layers,num_attention_heads=4,
        num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,
        linear_num_value_heads=4,linear_conv_kernel_dim=4,layer_types=lt,
        tie_word_embeddings=False,rope_parameters=dict(rope_type='default',rope_theta=10000000,partial_rotary_factor=0.25,
        mrope_section=[1,1,0],mrope_interleaved=True))
    cfg._attn_implementation='sdpa';return cfg
def tiny_model(cfg,seed=0):
    torch.manual_seed(seed);hf=M.Qwen3_5ForCausalLM(cfg).eval().float()
    with torch.no_grad():
        for n,p in hf.named_parameters():
            if 'norm' in n or 'A_log' in n or 'dt_bias' in n:p.add_(0.3*torch.randn_like(p))
    return hf
def _tiny():
    cfg=tiny_config();hf=tiny_model(cfg,0)
    sd={('model.language_model.'+k[6:] if k.startswith('model.') else k):v.detach().clone() for k,v in hf.state_dict().items()}
    return Stream35(cfg=cfg,W=Weights(sd=sd)),hf,cfg,sd

# ------------------------------------------------------------------ selftest
def selftest():
    idle_priority();torch.set_num_threads(2);torch.manual_seed(0)
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    cfg=Qwen3_5TextConfig(vocab_size=97,hidden_size=64,intermediate_size=96,num_hidden_layers=4,num_attention_heads=4,
        num_key_value_heads=2,head_dim=16,linear_key_head_dim=8,linear_value_head_dim=8,linear_num_key_heads=2,
        linear_num_value_heads=4,linear_conv_kernel_dim=4,layer_types=['linear_attention','full_attention','linear_attention','full_attention'],
        tie_word_embeddings=False,rope_parameters=dict(rope_type='default',rope_theta=10000000,partial_rotary_factor=0.25,
        mrope_section=[1,1,0],mrope_interleaved=True))
    cfg._attn_implementation='sdpa'
    hf=M.Qwen3_5ForCausalLM(cfg).eval().float()
    with torch.no_grad():  # losowe niezerowe normy / A_log / dt_bias, zeby (1+w) i bramki byly testowane
        for n,p in hf.named_parameters():
            if 'norm' in n or 'A_log' in n or 'dt_bias' in n:p.add_(0.3*torch.randn_like(p))
    sd={k:v.detach().clone() for k,v in hf.state_dict().items()}
    sd={('model.language_model.'+k[6:] if k.startswith('model.') else k):v for k,v in sd.items()}  # uklad kluczy jak w realnym checkpoincie
    S=Stream35(cfg=cfg,W=Weights(sd=sd));res={}
    ids=torch.randint(0,97,(11,))
    with torch.no_grad():
        ref=hf(ids[None]).logits[0,-1]
        cap={}
        def hk(m,i):cap['a']=i[0][0,-1].clone()
        L=2;N=5;h=hf.model.layers[L].mlp.down_proj.register_forward_pre_hook(hk);hf(ids[None]);h.remove()
        def hz(m,i):x=i[0].clone();x[0,-1,N]=0;return (x,)
        h=hf.model.layers[L].mlp.down_proj.register_forward_pre_hook(hz);refz=hf(ids[None]).logits[0,-1];h.remove()
        L3=3;h=hf.model.layers[L3].mlp.down_proj.register_forward_pre_hook(hz);refz3=hf(ids[None]).logits[0,-1];h.remove()
    lg,_=S.run(ids);res['logits_maxdiff']=float((lg-ref).abs().max())
    hk1=dict(layer=L,neuron=N,zero=False);lg2,_=S.run(ids,hook=hk1);res['act_diff']=float((hk1['act']-cap['a'][N]).abs());res['act']=float(hk1['act'])
    res['readonly_hook_maxdiff']=float((lg2-ref).abs().max())
    hk2=dict(layer=L,neuron=N);lz,_=S.run(ids,hook=hk2);res['ablated_vs_hf_maxdiff']=float((lz-refz).abs().max())
    res['ablation_effect']=float((lz-lg).abs().max())
    hk3=dict(layer=L3,neuron=N);lz3,_=S.run(ids,hook=hk3);res['ablated_full_layer_vs_hf']=float((lz3-refz3).abs().max())
    try:  # sciscly zbior kluczy: brak klucza i nadmiarowy klucz musza wywolac blad
        bad=dict(sd);bad.pop('model.language_model.layers.0.linear_attn.A_log');Stream35(cfg=cfg,W=Weights(sd=bad)).load(0);res['strict_missing']=False
    except AssertionError:res['strict_missing']=True
    try:
        bad=dict(sd);bad['model.language_model.layers.1.extra']=torch.zeros(1);Stream35(cfg=cfg,W=Weights(sd=bad)).load(1);res['strict_extra']=False
    except AssertionError:res['strict_extra']=True
    tol=1e-4
    ok=(res['logits_maxdiff']<tol and res['act_diff']<tol and res['readonly_hook_maxdiff']<tol and res['ablated_vs_hf_maxdiff']<tol
        and res['ablated_full_layer_vs_hf']<tol and res['ablation_effect']>1e-3 and res['strict_missing'] and res['strict_extra'])
    res['PASS']=bool(ok);res['types']=cfg.layer_types;res['tol']=tol
    out=Path(__file__).resolve().parents[1]/'analysis'/'atlas'/'stream_qwen35_selftest.json';out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(res,indent=1));print(json.dumps(res,indent=1));return ok

if __name__=='__main__':
    if '--selftest' in sys.argv:sys.exit(0 if (selftest() and selftest_variants()) else 1)
    if '--selftest-variants' in sys.argv:sys.exit(0 if selftest_variants() else 1)
    print(__doc__)

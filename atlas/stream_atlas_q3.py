"""Qwen3 adapter for atlas.stream_atlas (test I3, 2026-11-11). stream_atlas.py itself is NOT modified (its sha is frozen in the
prediction of test I / Qwen2.5).

Why: stream_atlas.Streamer builds transformers' Qwen2DecoderLayer and loads weights with load_state_dict(strict=False). For a Qwen3
checkpoint that silently DROPS self_attn.q_norm / self_attn.k_norm (Qwen3 has per-head RMSNorm on q and k) and, for Qwen3-32B,
mis-sizes the attention (64 heads x head_dim 128 = 8192 != hidden 5120). Streamer3 builds Qwen3DecoderLayer / Qwen3RMSNorm /
Qwen3RotaryEmbedding and checks on every layer load that the checkpoint keys and the module parameters match EXACTLY (no missing,
no unexpected) -> a silent drop is impossible.

install() replaces stream_atlas.Streamer by Streamer3 in-process; stream_atlas.main / heavy_I3_test then use it unchanged (main looks the
name up as a module global at call time). The pre-hook (_pre: zero/capture the down_proj input, last token) and step() are inherited
unchanged from stream_atlas.Streamer.
Equivalence check vs the full HF model: python -m atlas.stream_atlas_q3 <model_dir> (writes analysis/atlas/heavy_1110/I_qwen3_compat/).
"""
import sys,os,json,time
from pathlib import Path
import torch
from transformers import AutoConfig
from transformers.models.qwen3 import modeling_qwen3 as Q3
from atlas import stream_atlas as SA
from atlas.stream_redundancy import Weights
ROOT=Path(__file__).resolve().parents[1]
class Streamer3(SA.Streamer):
    def __init__(s,path):
        s.cfg=AutoConfig.from_pretrained(path);s.cfg._attn_implementation='sdpa'
        assert s.cfg.model_type=='qwen3',('Streamer3 is for qwen3 only',s.cfg.model_type)
        assert all(t=='full_attention' for t in (getattr(s.cfg,'layer_types',None) or ['full_attention'])),'sliding/other attention not supported'
        assert not getattr(s.cfg,'use_sliding_window',False)
        s.W=Weights(path)
        s.emb=torch.nn.Embedding.from_pretrained(s.W.get('model.embed_tokens.weight'));s.rot=Q3.Qwen3RotaryEmbedding(s.cfg)
        s.layer=Q3.Qwen3DecoderLayer(s.cfg,0).eval();s.norm=Q3.Qwen3RMSNorm(s.cfg.hidden_size,eps=s.cfg.rms_norm_eps)
        s.norm.weight.data=s.W.get('model.norm.weight')
        s.head=s.W.get('lm_head.weight') if 'lm_head.weight' in s.W.keys else s.W.get('model.embed_tokens.weight')
        s.L=s.cfg.num_hidden_layers;s.mode=None;s.cap=None;s.zero=[];s.cur=0
        s.layer.mlp.down_proj.register_forward_pre_hook(s._pre)
        want=set(s.layer.state_dict().keys())
        orig=s.layer.load_state_dict
        def strict_load(sd,strict=False,**kw):   # callers pass strict=False; we enforce exact key match ourselves
            got=set(sd.keys());assert got==want,('Qwen3 layer key mismatch',sorted(want-got),sorted(got-want))
            return orig(sd,strict=True,**kw)
        s.layer.load_state_dict=strict_load
def install():
    SA.Streamer=Streamer3;return SA
# ------------------------------------------------------------------ equivalence check vs full HF model
def compat(model_dir,n_layers_check=None):
    """last-token logits + an ablation (zero 3 neurons of a mid layer) of Streamer3 vs AutoModelForCausalLM, fp32, on 6 prompts.
    Also shows that the UNPATCHED stream_atlas.Streamer (Qwen2 classes) does NOT match a Qwen3 model."""
    from transformers import AutoModelForCausalLM,AutoTokenizer
    path=Path(model_dir);tok=AutoTokenizer.from_pretrained(path)
    texts=['The keys to the cabinet','She said that he','Paris is the capital of','The two dogs','Yesterday I walk','The opposite of hot is']
    ids=[tok(t,add_special_tokens=False)['input_ids'] for t in texts]
    def stream(S,zero=None):
        out=[]
        with torch.inference_mode():
            for x in ids:
                h=S.emb(torch.tensor([x]))
                for l in range(S.L):
                    S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l;S.zero=[(slice(0,1),zero)] if zero else []
                    h=S.step(h)
                S.zero=[];out.append((S.norm(h[:,-1])@S.head.T)[0])
        return torch.stack(out)
    S3=Streamer3(path);L=S3.L;lz=L//2;zero={lz:[0,1,2]}
    a3=stream(S3);z3=stream(S3,zero)
    M=AutoModelForCausalLM.from_pretrained(path,dtype=torch.float32).eval()
    def hook(mod,args):
        h=args[0].clone();h[:,-1,[0,1,2]]=0;return (h,)
    ref=[];refz=[]
    with torch.inference_mode():
        for x in ids:ref.append(M(torch.tensor([x])).logits[0,-1])
        hh=M.model.layers[lz].mlp.down_proj.register_forward_pre_hook(hook)
        for x in ids:refz.append(M(torch.tensor([x])).logits[0,-1])
        hh.remove()
    ref=torch.stack(ref);refz=torch.stack(refz);del M
    try:
        assert SA.Streamer is not Streamer3,'compat must run without install()'
        a2=stream(SA.Streamer(path));q2=float((a2-ref).abs().max())
    except Exception as e:q2=f'error: {e!r}'
    lp=lambda z:torch.log_softmax(z,-1)
    r=dict(model=str(path),n_prompts=len(texts),layers=L,
           max_abs_logit_diff=float((a3-ref).abs().max()),max_abs_logprob_diff=float((lp(a3)-lp(ref)).abs().max()),
           argmax_agree=float((a3.argmax(-1)==ref.argmax(-1)).float().mean()),
           ablation_effect_ref=float((lp(refz)-lp(ref)).abs().max()),ablation_max_abs_logprob_diff=float(((lp(z3)-lp(a3))-(lp(refz)-lp(ref))).abs().max()),
           ref_logit_scale=float(ref.abs().max()),unpatched_qwen2_streamer_max_abs_logit_diff=q2)
    return r
if __name__=='__main__':
    torch.set_num_threads(2)
    try:
        import psutil;psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    md=sys.argv[1] if len(sys.argv)>1 else str(ROOT/'models'/'Qwen3-1.7B-Base')
    r=compat(md);print(json.dumps(r,indent=1),flush=True)
    od=ROOT/'analysis'/'atlas'/'heavy_1110'/'I_qwen3_compat';od.mkdir(parents=True,exist_ok=True)
    (od/f'compat_{Path(md).name}.json').write_text(json.dumps(dict(r,finished=time.strftime('%Y-%m-%d %H:%M:%S')),indent=1),encoding='utf-8')

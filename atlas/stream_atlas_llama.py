"""Llama-arch adapter for atlas.stream_atlas (FAMILIES 2026-11-18: Yi-6B/9B, Falcon3-7B/10B-Base, Mistral-7B-v0.1, SOLAR-10.7B).
stream_atlas.py is NOT modified (sha frozen in earlier predictions).

Why: stream_atlas.Streamer builds Qwen2DecoderLayer (q/k/v WITH bias) and loads with strict=False -> for a Llama/Mistral
checkpoint (attention_bias=False) the q/k/v biases would stay at random init SILENTLY. StreamerL builds LlamaDecoderLayer /
LlamaRMSNorm / LlamaRotaryEmbedding and enforces an exact key match on every layer load (like stream_atlas_q3).
Mistral-7B-v0.1 (model_type mistral, sliding_window 4096) runs through the Llama layer: identical math for prompts shorter than
the window (our prompts < 40 tokens); asserted below.
NOT RUN at creation (machine busy). Before use: python -m atlas.stream_atlas_llama --selftest (tiny random Llama, no real weights),
then the real-weights check, analysis/families_20261118/PLAN.md section 1.
"""
import sys,tempfile
from pathlib import Path
import torch
from transformers import AutoConfig,LlamaConfig
from transformers.models.llama import modeling_llama as L
from atlas import stream_atlas as SA
from atlas.stream_redundancy import Weights
ROOT=Path(__file__).resolve().parents[1]
MAX_PROMPT=256
def llama_cfg(path):
    c=AutoConfig.from_pretrained(path)
    assert c.model_type in('llama','mistral'),('StreamerL: llama/mistral only',c.model_type)
    assert not getattr(c,'attention_bias',False) and not getattr(c,'mlp_bias',False)
    rs=getattr(c,'rope_scaling',None)  # transformers 5.x: {'rope_theta':..,'rope_type':'default'} (18.11 fix; było in(None,{}))
    assert c.hidden_act=='silu' and (rs in(None,{}) or rs.get('rope_type','default')=='default')
    if c.model_type=='mistral':
        assert (c.sliding_window or 10**9)>MAX_PROMPT
        d=c.to_dict()
        for k in('model_type','architectures','sliding_window','transformers_version'):d.pop(k,None)
        c=LlamaConfig(**d)
    c._attn_implementation='sdpa';return c
class StreamerL(SA.Streamer):
    def __init__(s,path):
        s.cfg=llama_cfg(path);s.W=Weights(path)
        s.emb=torch.nn.Embedding.from_pretrained(s.W.get('model.embed_tokens.weight'));s.rot=L.LlamaRotaryEmbedding(s.cfg)
        s.layer=L.LlamaDecoderLayer(s.cfg,0).eval();s.norm=L.LlamaRMSNorm(s.cfg.hidden_size,eps=s.cfg.rms_norm_eps)
        s.norm.weight.data=s.W.get('model.norm.weight')
        s.head=s.W.get('lm_head.weight') if 'lm_head.weight' in s.W.keys else s.W.get('model.embed_tokens.weight')
        s.L=s.cfg.num_hidden_layers;s.mode=None;s.cap=None;s.zero=[];s.cur=0
        s.layer.mlp.down_proj.register_forward_pre_hook(s._pre)
        want=set(s.layer.state_dict().keys());orig=s.layer.load_state_dict
        def strict_load(sd,strict=False,**kw):
            got=set(sd.keys());assert got==want,('Llama layer key mismatch',sorted(want-got),sorted(got-want))
            return orig(sd,strict=True,**kw)
        s.layer.load_state_dict=strict_load
def install():
    SA.Streamer=StreamerL;return SA
def selftest():
    """tiny random LlamaForCausalLM in a temp dir: StreamerL logits + 3-neuron ablation vs the HF model (fp32)."""
    from transformers import LlamaForCausalLM
    from safetensors.torch import save_file
    torch.manual_seed(0)
    cfg=LlamaConfig(vocab_size=200,hidden_size=64,intermediate_size=96,num_hidden_layers=4,num_attention_heads=4,
                    num_key_value_heads=2,rope_theta=5e6)
    M=LlamaForCausalLM(cfg).eval();d=Path(tempfile.mkdtemp());cfg.save_pretrained(d)
    save_file({k:v.contiguous() for k,v in M.state_dict().items()},str(d/'model.safetensors'))
    S=StreamerL(d);ids=[[5,17,33,2,9],[7,7,100,3]];lz=2;zn=[0,1,2]
    def run(zero):
        o=[]
        with torch.inference_mode():
            for x in ids:
                h=S.emb(torch.tensor([x]))
                for l in range(S.L):
                    S.layer.load_state_dict(S.W.layer_sd(l),strict=False);S.cur=l
                    S.zero=[(slice(0,1),{lz:zn})] if zero else [];h=S.step(h)
                S.zero=[];o.append((S.norm(h[:,-1])@S.head.T)[0])
        return torch.stack(o)
    def ref(zero):
        hk=None
        if zero:
            def f(m,a):
                h=a[0].clone();h[:,-1,zn]=0;return (h,)
            hk=M.model.layers[lz].mlp.down_proj.register_forward_pre_hook(f)
        with torch.inference_mode():r=torch.stack([M(torch.tensor([x])).logits[0,-1] for x in ids])
        if hk:hk.remove()
        return r
    a,z,ra,rz=run(False),run(True),ref(False),ref(True)
    r=dict(max_abs_logit_diff=float((a-ra).abs().max()),ablation_diff=float(((z-a)-(rz-ra)).abs().max()),
           ablation_effect=float((rz-ra).abs().max()))
    print(r);assert r['max_abs_logit_diff']<1e-4 and r['ablation_diff']<1e-4 and r['ablation_effect']>1e-4;return r
if __name__=='__main__':
    torch.set_num_threads(2)
    if '--selftest' in sys.argv:selftest()

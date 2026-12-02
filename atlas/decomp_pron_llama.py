"""Llama-arch (Yi-6B/Yi-9B) wariant atlas.decomp_pron.Stream dla LINEAGE v5 E3 (22.11.2026). decomp_pron.py NIE jest zmieniany
(sha zamrożone w E0). Różnice wobec Stream (Qwen2): LlamaDecoderLayer / LlamaRotaryEmbedding, konfiguracja przez
atlas.stream_atlas_llama.llama_cfg (asercje: llama/mistral, bez biasów q/k/v/mlp, silu, rope_type default) oraz ścisła zgodność kluczy
warstwy przy każdym load (brak cichych losowych biasów). step_last / base_pass / run_group / direct_terms dziedziczone bez zmian
(F.linear z bias=None jest poprawne dla Llama). Selftest: tests in analysis/lineage_v5_20261121/mini_model_check_e3.py (HF fp32)."""
import torch
from transformers.models.llama import modeling_llama as LM
from atlas import decomp_pron as DP
from atlas.stream_redundancy import Weights
from atlas.stream_atlas_llama import llama_cfg


class StreamL(DP.Stream):
    def __init__(s, path):
        s.cfg = llama_cfg(path); s.W = Weights(path)
        s.layer = LM.LlamaDecoderLayer(s.cfg, 0).eval(); s.rot = LM.LlamaRotaryEmbedding(s.cfg); s.eps = s.cfg.rms_norm_eps
        s.g = s.W.get('model.norm.weight'); s.hkey = 'lm_head.weight' if 'lm_head.weight' in s.W.keys else 'model.embed_tokens.weight'
        s.L = s.cfg.num_hidden_layers; s.ff = s.cfg.intermediate_size; s.d = s.cfg.hidden_size; s.nh = s.cfg.num_attention_heads; s.nkv = s.cfg.num_key_value_heads
        A = s.layer.self_attn; s.hd = getattr(A, 'head_dim', s.d // s.nh); s.scaling = getattr(A, 'scaling', s.hd ** -0.5)
        assert A.q_proj.bias is None and A.k_proj.bias is None, 'Llama: bez biasów'
        s.cur = -1; s.want = False; s.cap = None; s.wantkv = False; s.kv = None; s.cs = {}
        s.layer.mlp.down_proj.register_forward_pre_hook(s._down); A.k_proj.register_forward_hook(s._k); A.v_proj.register_forward_hook(s._v)
        s.names = [k for k in s.layer.state_dict()]

    def load(s, l):
        p = f'model.layers.{l}.'; have = {k[len(p):] for k in s.W.keys if k.startswith(p)}
        assert have == set(s.names), ('Llama: klucze warstwy != moduł', l, sorted(set(s.names) - have), sorted(have - set(s.names)))
        DP.Stream.load(s, l)


def make_stream(path):
    from transformers import AutoConfig
    mt = AutoConfig.from_pretrained(path).model_type
    return StreamL(path) if mt in ('llama', 'mistral') else DP.Stream(path)

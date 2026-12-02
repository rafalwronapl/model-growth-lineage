"""Model loading and hooks on native MLP neurons (input of mlp.down_proj), any local HF causal LM.

name=None -> historical Qwen3-0.6B-Base via the exact E031 loader (lab reference).
name='<dir>' -> interpretability-lab/models/<dir> via transformers (Qwen2.5, Qwen3, Qwen3.5,
Gemma-2/3, Llama-3.2). The lm_head is bypassed: margins use only two head rows at the last
token (with final-logit softcap applied manually when the model has one).
"""
import sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer

class _Identity(torch.nn.Module):
    def forward(self,x):return x

def _load(name,dtype):
    if name in (None,'qwen3-0.6b'):
        from e031.loading import load
        return load(ROOT/'model'),ROOT/'model'
    path=ROOT/'models'/name if (ROOT/'models'/name).exists() else Path(name)
    from transformers import AutoModelForCausalLM
    try:
        m=AutoModelForCausalLM.from_pretrained(path,dtype=dtype,attn_implementation='eager',local_files_only=True)
    except Exception:
        from transformers import AutoModelForImageTextToText
        m=AutoModelForImageTextToText.from_pretrained(path,dtype=dtype,attn_implementation='eager',local_files_only=True)
    return m,path

class Atlas:
    def __init__(self,name=None,threads=4,dtype=torch.float32):
        torch.set_num_threads(threads)
        self.name=name or 'qwen3-0.6b'
        self.model,path=_load(name,dtype);self.model.eval()
        for p in self.model.parameters():p.requires_grad_(False)
        self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        mods=[(n,m) for n,m in self.model.named_modules() if (n.endswith('mlp.down_proj') or n.endswith('mlp.dense_4h_to_h') or n.endswith('mlp.c_proj')) and not any(v in n for v in ('visual','vision'))]
        self.layer_names=[n for n,_ in mods];self.downs=[m for _,m in mods];self.L=len(mods)
        self.N=self.downs[0].in_features
        # head bypass
        self.head=self.model.get_output_embeddings();self.W=self.head.weight
        cfg=getattr(self.model.config,'text_config',self.model.config)
        self.softcap=getattr(cfg,'final_logit_softcapping',None)
        for c in (self.model.config,cfg):
            if getattr(c,'final_logit_softcapping',None):c.final_logit_softcapping=None
        self.model.set_output_embeddings(_Identity()) if hasattr(self.model,'set_output_embeddings') else None
        if self.model.get_output_embeddings() is self.head:  # fallback
            self.head.forward=lambda x:x
        self.mode=None;self.acts=[None]*self.L;self.zero=None
        for i,d in enumerate(self.downs):d.register_forward_pre_hook(self._hook(i))
        def emb(module,args,out):
            if self.mode=='grad':return out.detach().requires_grad_(True)
        self.model.get_input_embeddings().register_forward_hook(emb)
        self.bos=[]
        if self.tok.bos_token_id is not None and getattr(self.tok,'add_bos_token',False):self.bos=[self.tok.bos_token_id]
        if 'gemma' in self.name.lower() or 'llama' in self.name.lower():self.bos=[self.tok.bos_token_id]
    def _hook(self,i):
        def pre(module,args):
            h=args[0]
            if self.mode=='grad':
                h.retain_grad();self.acts[i]=h
            elif self.mode=='zero' and self.zero is not None:
                sel=self.zero.get(i)
                if sel is not None:
                    h=h.clone()
                    if isinstance(sel,dict):
                        for n,f in sel.items():h[:,-1,n]=h[:,-1,n]*f
                    else:h[:,-1,sel]=0
                    return (h,)
            elif self.mode=='capture':
                self.acts[i]=h[:,-1].detach().float()
        return pre
    def ids(self,texts):
        return [self.bos+self.tok(t,add_special_tokens=False)['input_ids'] for t in texts]
    def token_id(self,s):
        t=self.tok(s,add_special_tokens=False)['input_ids']
        return t[0] if len(t)==1 else None
    def _pair_margin(self,input_ids,pos,neg):
        x=torch.tensor(input_ids)
        out=self.model(input_ids=x,use_cache=False)
        h=out.logits[:,-1].float()
        lp=(h*self.W[pos].float()).sum(-1);ln=(h*self.W[neg].float()).sum(-1)
        if self.softcap:lp=self.softcap*torch.tanh(lp/self.softcap);ln=self.softcap*torch.tanh(ln/self.softcap)
        return lp-ln
    def margins_and_grads(self,input_ids,pos,neg):
        self.mode='grad'
        try:
            with torch.enable_grad():
                m=self._pair_margin(input_ids,pos,neg);m.sum().backward()
            a=torch.stack([h[:,-1].detach().float() for h in self.acts])
            g=torch.stack([h.grad[:,-1].float() for h in self.acts])
            return m.detach(),a,g
        finally:
            self.mode=None;self.acts=[None]*self.L
    @torch.inference_mode()
    def margins(self,input_ids,pos,neg,zero=None):
        self.mode='zero' if zero else None;self.zero=zero
        try:return self._pair_margin(input_ids,pos,neg).float()
        finally:self.mode=None;self.zero=None
    @torch.inference_mode()
    def last_logprobs(self,input_ids,zero=None):
        """Full next-token log-probabilities at the last position (B,V); zero as in margins."""
        self.mode='zero' if zero else None;self.zero=zero
        try:
            h=self.model(input_ids=torch.tensor(input_ids),use_cache=False).logits[:,-1].float()
            lg=h@self.W.float().T
            if self.softcap:lg=self.softcap*torch.tanh(lg/self.softcap)
            return torch.log_softmax(lg,-1)
        finally:self.mode=None;self.zero=None
    @torch.inference_mode()
    def capture(self,input_ids):
        self.mode='capture'
        try:
            self.model(input_ids=torch.tensor(input_ids),use_cache=False)
            return torch.stack(self.acts)
        finally:self.mode=None;self.acts=[None]*self.L

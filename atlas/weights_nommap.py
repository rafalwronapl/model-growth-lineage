"""WeightsNoMmap (24.11): odczyt tensorów safetensors BEZ mmap — zamiennik atlas.stream_redundancy.Weights (to samo API: .keys, .get, .layer_sd).
Powód: Mistral-7B adapter v2 rc 0xC0000005 w safe_open(...).get_tensor (natywny odczyt zmapowanego widoku pod presją pamięci; shard 9,9 GB).
stream_redundancy.py jest ZAMROŻONY (analysis/olmo_rl_atlas_20261118/run/FROZEN.json, sha bda90917...) -> osobny moduł, patrz docs/ANEKS_WEIGHTS_NOMMAP_20261124.md.
Nagłówek każdego pliku czytany raz (cache); tensor: f.seek(8+hdr+off) + readinto do bytearray -> torch.frombuffer.view(dtype).reshape -> .float()."""
import json,struct
from pathlib import Path
import torch
DT={'BF16':torch.bfloat16,'F16':torch.float16,'F32':torch.float32}
class WeightsNoMmap:
    def __init__(s,path):
        s.keys={};s.meta={}
        for f in sorted(Path(path).glob('*.safetensors')):
            with open(f,'rb') as fh:
                n=struct.unpack('<Q',fh.read(8))[0];h=json.loads(fh.read(n))
            h.pop('__metadata__',None);base=8+n
            for k,v in h.items():s.keys[k]=f;s.meta[k]=(base,v)
    def get(s,k):
        base,v=s.meta[k];a,b=v['data_offsets'];dt=DT[v['dtype']]
        buf=bytearray(b-a)
        if b>a:
            with open(s.keys[k],'rb',buffering=0) as fh:
                fh.seek(base+a);mv=memoryview(buf);got=0
                while got<len(buf):
                    r=fh.readinto(mv[got:])
                    if not r:raise IOError(f'short read {k}')
                    got+=r
        t=torch.frombuffer(buf,dtype=torch.uint8) if b>a else torch.empty(0,dtype=torch.uint8)
        return t.view(dt).reshape(v['shape']).float()
    def layer_sd(s,l):
        p=f'model.layers.{l}.';return {k[len(p):]:s.get(k) for k in s.keys if k.startswith(p)}

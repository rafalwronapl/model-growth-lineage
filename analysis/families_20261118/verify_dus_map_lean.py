"""Lean variant of verify_dus_map.py (18.11) after the Yi run segfaulted under memory pressure after child layer 7.
Differences (method identical otherwise; same features, same hypothesis map, same output schema):
- R=64 gate rows by default (verify_dus_map used 256); features kept fp32 but tiny (64x4096 = 1 MB/layer).
- no mmap: own safetensors header parser + seek/read of only the needed rows; gc.collect() after every layer; no full tensors.
- checkpoint after every child layer (dus_map_<pair>.partial.json) -> resume skips done layers.
- waits (poll 60 s) until psutil available >= MIN_AVAIL_GB (default 1.5) before starting and before each child layer.
- BelowNormal + IDLE priority class where possible, 1 torch thread.
Output: dus_map_<pair>.json (same keys as verify_dus_map + 'variant':'lean','R').
Usage: python analysis/families_20261118/verify_dus_map_lean.py Yi [R=64]
"""
import sys,json,time,gc,os
from pathlib import Path
import torch
from safetensors import safe_open
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).parent
sys.path.insert(0,str(OUT))
from verify_dus_map import PAIRS,hyp
MIN_AVAIL_GB=float(os.environ.get('MIN_AVAIL_GB','1.5'))
def avail_gb():
    import psutil;return psutil.virtual_memory().available/2**30
def wait_ram(tag):
    t=0
    while avail_gb()<MIN_AVAIL_GB:
        if t%10==0:print(time.strftime('%H:%M:%S'),'wait RAM',tag,round(avail_gb(),2),'GiB',flush=True)
        time.sleep(60);t+=1
DT={'BF16':(torch.bfloat16,2),'F16':(torch.float16,2),'F32':(torch.float32,4)}
class W:
    """NO mmap (safe_open mmaps the whole shard -> os error 1455 'paging file too small' at 2.9 GiB free, 18.11):
    parse the safetensors header ourselves and read only the needed bytes with seek/read."""
    def __init__(s,m):
        s.k={}
        for f in sorted((ROOT/'models'/m).glob('*.safetensors')):
            with open(f,'rb') as h:
                n=int.from_bytes(h.read(8),'little');hd=json.loads(h.read(n))
            for k,v in hd.items():
                if k!='__metadata__':s.k[k]=(str(f),8+n,v)
    def rows(s,k,r=None):
        f,base,v=s.k[k];dt,sz=DT[v['dtype']];shp=v['shape'];a,b=v['data_offsets']
        per=sz*(1 if len(shp)==1 else shp[1]);nb=(b-a) if r is None or len(shp)==1 else per*r
        with open(f,'rb') as h:
            h.seek(base+a);buf=bytearray(h.read(nb))
        return torch.frombuffer(buf,dtype=dt).float().clone()
def feats(w,l,R):
    p=f'model.layers.{l}.'
    return [w.rows(p+'input_layernorm.weight'),w.rows(p+'post_attention_layernorm.weight'),w.rows(p+'mlp.gate_proj.weight',R)]
def main(pair='Yi',R='64'):
    R=int(R);a,b=PAIRS[pair]
    ca=json.load(open(ROOT/'models'/a/'config.json'));cb=json.load(open(ROOT/'models'/b/'config.json'))
    assert ca['intermediate_size']==cb['intermediate_size'] and ca['hidden_size']==cb['hidden_size']
    LA,LB=ca['num_hidden_layers'],cb['num_hidden_layers']
    PF=OUT/f'dus_map_{pair}.partial.json'
    res=json.load(open(PF))['layers'] if PF.exists() else []
    wait_ram('parent');wa=W(a);FA=[]
    for i in range(LA):
        FA.append(feats(wa,i,R));gc.collect()
    print('parent features done',flush=True);wb=W(b)
    cos=lambda x,y:float(torch.nn.functional.cosine_similarity(x,y,0))
    for j in range(len(res),LB):
        wait_ram(f'child {j}')
        fb=feats(wb,j,R)
        C=torch.tensor([[cos(x,y) for x,y in zip(FA[i],fb)] for i in range(LA)])
        g=C[:,2];o=torch.argsort(g,descending=True)
        res.append(dict(child=j,best_parent=int(o[0]),gate_cos=float(g[o[0]]),second=int(o[1]),gate_cos2=float(g[o[1]]),
                        ln_in_cos=float(C[o[0],0]),ln_post_cos=float(C[o[0],1]),hyp=hyp(pair,j),agree=int(o[0])==hyp(pair,j),
                        gate_cos_all=[round(float(v),4) for v in g]))
        print(json.dumps({k:v for k,v in res[-1].items() if k!='gate_cos_all'}),flush=True)
        PF.write_text(json.dumps(dict(layers=res)),encoding='utf-8');del fb,C;gc.collect()
    s=dict(pair=pair,parent=a,child=b,R=R,variant='lean',agree=sum(r['agree'] for r in res),n=LB,layers=res,
           finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    (OUT/f'dus_map_{pair}.json').write_text(json.dumps(s,indent=1),encoding='utf-8');PF.unlink(missing_ok=True)
    print('DONE agree',s['agree'],'/',LB,flush=True)
if __name__=='__main__':
    try:
        import psutil;p=psutil.Process()
        try:p.nice(psutil.IDLE_PRIORITY_CLASS)
        except Exception:p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:pass
    torch.set_num_threads(1);main(*sys.argv[1:])

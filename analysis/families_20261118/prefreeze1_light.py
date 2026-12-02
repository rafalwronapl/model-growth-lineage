"""Lekkie kroki przed freeze 1 (Runda 2, 18.11), 0 forwardów, <=1,5 GiB RAM, IDLE, 1 wątek, czeka na >=1,5 GiB wolnego.
 --m1      Falcon3 M1: czy dziecko 21-30 to permutacja/kopia wierszy rodzica pod innym indeksem. Dla 32 wierszy gate każdej
           warstwy dziecka 21-30: max |cos| po WSZYSTKICH wierszach gate rodzica 18-21 (+ kontrola pozytywna: dziecko 19 i 33
           vs rodzic 19/21 — powinno dać ~0,8-0,9 pod tym samym indeksem; null: dziecko 5 vs rodzic 20).
           Wynik: m1_falcon3_perm.json.
 --bos     SOLAR: rows_sha z BOS (id <s> doklejany do ids) dla Mistral i SOLAR, równość ids. Wynik: rows_bos_SOLAR.json.
"""
import sys,json,time,gc,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(HERE))
import torch
from verify_dus_map_lean import W,wait_ram
def m1():
    wp=W('Falcon3-7B-Base');wc=W('Falcon3-10B-Base');R=32;out=dict(R=R,pairs=[])
    def full(w,l):return w.rows(f'model.layers.{l}.mlp.gate_proj.weight').view(-1,3072)
    def test(cl,pl):
        wait_ram(f'c{cl}p{pl}')
        P=torch.nn.functional.normalize(full(wp,pl),dim=1)
        C=torch.nn.functional.normalize(wc.rows(f'model.layers.{cl}.mlp.gate_proj.weight',R).view(R,3072),dim=1)
        S=(C@P.T).abs();mx,arg=S.max(1)
        r=dict(child=cl,parent=pl,max_abs_cos_median=float(mx.median()),max_abs_cos_max=float(mx.max()),
               same_index_frac=float((arg==torch.arange(R)).float().mean()),diag_cos_median=float(S[torch.arange(R),torch.arange(R)].median()))
        print(json.dumps(r),flush=True);out['pairs'].append(r);del P,C,S;gc.collect()
    for cl,pl in [(19,19),(33,21),(5,20)]:test(cl,pl)          # kontrola pozytywna x2, null
    for pl in (18,19,20,21):
        for cl in range(21,31):test(cl,pl)
    out['finished']=time.strftime('%Y-%m-%d %H:%M:%S');(HERE/'m1_falcon3_perm.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
def bos():
    from transformers import AutoTokenizer
    from atlas.stream_redundancy import Shim
    from atlas import heavy_F_common as F
    R={}
    for m in F.PAIRS['SOLAR']:
        tok=AutoTokenizer.from_pretrained(str(F.model_dir(m)));fit,test,info=F.rows(Shim(tok))
        ids=[[tok.bos_token_id]+list(r['ids']) for r in fit+test];R[m]=dict(bos=tok.bos_token_id,ids=ids,info=F.sha_obj(info))
    a,b=F.PAIRS['SOLAR']
    res=dict(bos_ids={m:R[m]['bos'] for m in R},ids_equal=R[a]['ids']==R[b]['ids'],split_info_equal=R[a]['info']==R[b]['info'],
             n_rows=len(R[a]['ids']),rows_sha_bos=F.sha_obj([(r) for r in R[a]['ids']]),
             note='rows_sha_bos = sha_obj listy ids z BOS (kolejność fit+test); heavy_F_run musi liczyć ten sam sha')
    print(res,flush=True);(HERE/'rows_bos_SOLAR.json').write_text(json.dumps(res,indent=1),encoding='utf-8')
if __name__=='__main__':
    try:
        import psutil;psutil.Process().nice(psutil.IDLE_PRIORITY_CLASS)
    except Exception:pass
    torch.set_num_threads(1)
    if '--bos' in sys.argv:bos()
    if '--m1' in sys.argv:m1()

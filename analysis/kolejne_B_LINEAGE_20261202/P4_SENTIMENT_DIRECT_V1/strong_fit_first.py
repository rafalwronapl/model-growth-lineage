"""First approved design unit: parent FIT only, L24N2454, ten negative blocks."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from matched_fit import layer_features, match_layer, NoMatch

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parent
LAB=PROJECT.parents[1]
OUT=HERE/"strong_fit_first"
SOURCE="L24N2454"
sys.path[:0]=[str(PROJECT/"P4_mediatory_yi"),str(LAB)]
import torch
import run_p4 as p4
from atlas import decomp_pron_llama as stream
from screen_parent import digest,load


def parent_context():
    identity=load(HERE/"parent_screen/identity.json")
    rows=identity["rows"]
    idx=[i for i,r in enumerate(rows) if r["cls"]=="neg"]
    expected=load(HERE/"parent_screen/units"/(SOURCE+".json"))
    if expected["key"]!=identity["key"] or expected["blocks"]!=[rows[i]["block"] for i in idx] or len(idx)!=10:
        raise ValueError("Parent FIT rows differ from screened source")
    if load(HERE/"parent_screen/result.json")["chosen"]["24"][0]!=SOURCE:
        raise ValueError("Incorrect prospective pilot source")
    model_path=LAB/"models"/p4.PARENT
    model_id={}
    for name in sorted(identity["model"]):
        shard=model_path/name
        fstat=shard.stat()
        meta=model_path/".cache/huggingface/download"/(name+".metadata")
        model_id[name]=[fstat.st_size,fstat.st_mtime_ns,meta.read_text().splitlines()[:2]]
    if model_id!=identity["model"]: raise ValueError("Model identity differs from parent FIT")
    cache=PROJECT/"P4_FIT_REVISED_READOUT/cache/Yi-6B_PRED_sentiment.pt"
    base=torch.load(cache,map_location="cpu",weights_only=False)
    key=p4.sha_obj(dict(rows=[(r["text"],r["ids"],r["pos_id"],r["neg_id"]) for r in rows],tl=[24]))
    if base["key"]!=key or base["model"]!=p4.PARENT or set(base["act"])!={24}:
        raise ValueError("Historical baseline does not match FIT rows")
    # Bind the baseline gated in the original screen to the current on-disk bytes.
    inputs=[HERE/"screen_parent.py",Path(p4.__file__),Path(stream.__file__),LAB/"atlas/decomp_pron.py",
            HERE/"source_inventory.json",model_path/"config.json",model_path/"model.safetensors.index.json"]
    cache_id=digest(cache)
    bound=p4.sha_obj(dict(sources={str(x):digest(x) for x in inputs},model=model_id,
                           rows=rows,baseline=cache_id,threads=p4.THREADS,tol=p4.TOL))
    if bound!=identity["key"]: raise ValueError("Parent FIT provenance mismatch")
    return rows,idx,model_path,base,expected


def main():
    p4.lowprio()
    p4.install_nommap()
    rows,idx,model_path,base,expected=parent_context()
    cfg=p4.Cfg(OUT,{"parent":model_path},None,[],roles=("parent",))
    p4.guard(cfg)
    model=stream.make_stream(model_path)
    index=torch.tensor(idx)
    q=p4.readout(model,base,index)
    col=model.W.get("model.layers.24.mlp.down_proj.weight")[:,2454].clone()
    sham=base["hin"][25][index].clone()
    abl=sham-base["act"][24][index,2454,None]*col[None]
    local={raw:i for i,raw in enumerate(idx)}
    key=p4.sha_obj(dict(screen=expected["key"], source=SOURCE,
                        code=[digest(Path(__file__)),digest(HERE/"matched_fit.py")]))
    stats={}
    tic=time.monotonic()
    for layer in range(25,model.L):
        path=OUT/f"L{layer}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as rec:
                if str(rec["key"])!=key: raise ValueError(f"Stale {path}")
                stats[layer]=(rec["features"],rec["scores"])
                sham=torch.from_numpy(rec["sham"]); abl=torch.from_numpy(rec["abl"])
            continue
        p4.guard(cfg)
        model.load(layer)
        weights=model.layer.mlp.down_proj.weight
        acts=[torch.empty(len(idx),model.ff) for _ in range(2)]
        for t,original in base["by"].items():
            subset=[(i,local[r]) for i,r in enumerate(original) if r in local]
            if not subset: continue
            slots,positions=map(list,zip(*subset))
            k,v=base["kv"][layer][t]
            for state,act in zip((sham,abl),acts):
                y,*_,a=p4.step_last_parts(model,state[positions],k[slots],v[slots],t)
                state[positions]=y; act[positions]=a
        ref=(base["hin"][layer+1] if layer+1<model.L else base["hfin"])[index]
        gap=float((sham-ref).abs().max())
        if gap>p4.TOL*(1+float(ref.abs().max())): raise ValueError("Base/KV mismatch")
        feats,scores=layer_features(acts[0].numpy(),acts[1].numpy(),weights.numpy(),q.numpy())
        temp=path.with_suffix(".tmp")
        with temp.open("wb") as out:
            np.savez(out,key=key,features=feats,scores=scores,sham=sham.numpy(),abl=abl.numpy(),gap=gap)
        temp.replace(path)
        stats[layer]=(feats,scores)
        done=layer-24
        print(f'{done}/{model.L-25} layers, {done/(model.L-25):.0%}, ETA {(time.monotonic()-tic)*(model.L-1-layer)/done:.1f}s',flush=True)
    margin=model.margin(abl,base["du"][index])-base["margin_base"][index]
    parity=float(np.max(np.abs(margin.numpy()-np.asarray(expected["effects"]))))
    if parity>1e-4: raise ValueError(f"Source ablation parity {parity}")
    best=sorted(((l,j,float(v)) for l,(_,scores) in stats.items() for j,v in enumerate(scores)),
                key=lambda x:(-abs(x[2]),x[0],x[1]))[:5]
    result=dict(key=key, source=SOURCE,blocks=[rows[i]["block"] for i in idx],top5=best,
                prediction_sign=int(np.sign(sum(x[2] for x in best))),source_parity=parity)
    matches=[]
    for layer in sorted({x[0] for x in best}):
        try:
            matches.extend(match_layer(SOURCE,layer,stats[layer][0],[j for l,j,_ in best if l==layer]))
        except NoMatch as e:
            result.update(status="STOP_MATCH",failed_layer=layer,reason=str(e))
            p4.jdump(OUT/"result.json",result)
            print(result["status"],"layer",layer,flush=True)
            return
    result.update(status="MATCHED_FIT",matches=matches)
    p4.jdump(OUT/"result.json",result)
    print(result["status"],flush=True)


if __name__=="__main__":
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/"worker.lock").open("a+b") as lock, torch.inference_mode():
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()

"""Prospective Yi-6B parent-only source screening on the changed readout FIT."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
LAB = PROJECT.parents[1]
OUT = HERE / "parent_screen"
FIT = PROJECT / "P4_FIT_REVISED_READOUT"
LAYERS = (24, 25, 26)
LIMIT_H = 1.0


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def eligible():
    data = load(HERE / "source_inventory.json")["layers"]
    return {l: [r["address"] for r in data[str(l)] if r["excluded_because"] is None] for l in LAYERS}


def rank(candidates, values):
    expected = {name for names in candidates.values() for name in names}
    if set(values) != expected or any(len(v) != 10 or not all(map(math.isfinite, v)) for v in values.values()):
        raise ValueError("Incomplete or nonfinite FIT effects")
    return {str(l): sorted(names, key=lambda a: (-abs(statistics.mean(values[a])), int(a.split("N")[1])))[:4]
            for l,names in candidates.items()}


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle,"sha256").hexdigest()


def read_unit(path, key, addr, blocks):
    row=load(path)
    if row["key"]!=key or row["address"]!=addr or row["blocks"]!=blocks:
        raise ValueError(f"Stale unit: {path}")
    if len(row["effects"])!=10 or not all(map(math.isfinite,row["effects"])) or not 0<row["seconds"]<float("inf"):
        raise ValueError(f"Invalid unit: {path}")
    return row


def main(mode):
    sys.path[:0]=[str(PROJECT/"P4_mediatory_yi"),str(LAB)]
    
    import torch
    import run_p4 as p4
    from atlas import decomp_pron_llama as stream
    from atlas.stream_redundancy import Shim
    from tools.pilot_gate import check
    from transformers import AutoTokenizer

    p4.lowprio()
    p4.install_nommap()
    model_dir=LAB/"models"/p4.PARENT
    blocks=load(FIT/"pilot.json")["parent"]["blocks"]
    if len(set(blocks))!=10 or len(blocks)!=10:
        raise ValueError("Require ten paired FIT blocks")
    shim=Shim(AutoTokenizer.from_pretrained(model_dir,local_files_only=True))
    rows=[]
    for block in blocks:
        for cls,desc,correct,wrong in (("pos","excellent and enjoyable"," positive"," negative"),
                                       ("neg","awful and deeply disappointing"," negative"," positive")):
            text=f"The visit to the {block} was {desc}. The overall sentiment was"
            rows.append(dict(text=text, ids=shim.ids([text])[0], block=block, cls=cls,
                             pos_id=shim.token_id(correct),neg_id=shim.token_id(wrong)))
    if any(None in (r["pos_id"],r["neg_id"]) or r["pos_id"]==r["neg_id"] for r in rows):
        raise ValueError("Invalid FIT tokenization")
    basefile=FIT/"cache"/"Yi-6B_PRED_sentiment.pt"
    meta=model_dir/".cache"/"huggingface"/"download"
    model_id={}
    for shard in sorted(model_dir.glob("*.safetensors")):
        stat=shard.stat()
        model_id[shard.name]=(stat.st_size, stat.st_mtime_ns,(meta/(shard.name+".metadata")).read_text().splitlines()[:2])
    if len(model_id)!=2: raise ValueError("Yi-6B shards missing")
    sources=[Path(__file__),Path(p4.__file__),Path(stream.__file__),LAB/"atlas/decomp_pron.py",
             HERE/"source_inventory.json",model_dir/"config.json", model_dir/"model.safetensors.index.json"]
    key=p4.sha_obj(dict(sources={str(x):digest(x) for x in sources}, model=model_id,
                        rows=rows, baseline=digest(basefile), threads=p4.THREADS,tol=p4.TOL))
    cfg=p4.Cfg(OUT,{"parent":model_dir},None,[],roles=("parent",))
    marker=OUT/"identity.json"
    if marker.exists() and load(marker)["key"]!=key:
        raise ValueError("Input identity changed. Preserve existing screen and use a separate output directory.")
    if not marker.exists(): p4.jdump(marker,dict(key=key,model=model_id,rows=rows))
    gate=OUT/"PILOT.json"
    if mode=="full" and (not gate.exists() or load(gate)["state"]!="PASS" or load(gate)["name"]!="P4-source-"+key):
        raise ValueError("Parent FIT timing gate required")
    if mode=="full" and load(gate)["eta_h"]>2:
        raise ValueError("Full pre-run review required above 2 hours")
    candidates=eligible()
    names=[a for l in LAYERS for a in candidates[l]]
    plan=[candidates[l][0] for l in LAYERS] if mode=="pilot" else names
    units={}
    for addr in names:
        path=cfg.units/(addr+".json")
        if path.exists(): units[addr]=read_unit(path,key,addr,blocks)
    extra_file=cfg.cache/"Yi-6B_PRED_sentiment.pt"
    provenance=OUT/"pilot_inputs.json"
    if mode=="full":
        receipt=load(gate)
        saved=load(provenance)
        if saved["key"]!=key or any(a not in units for a in saved["pilot_units"]):
            raise ValueError("Missing pilot units: rerun pilot")
        if sorted(saved["pilot_units"])!=sorted(candidates[l][0] for l in LAYERS):
            raise ValueError("Pilot units do not match the three layers")
        if len(units)<receipt["units_done"] or not extra_file.exists() or digest(extra_file)!=saved["base_digest"]:
            raise ValueError("Timing assumptions changed: rerun pilot")
        if any(saved["pilot_units"][a]!=digest(cfg.units/(a+".json")) for a in saved["pilot_units"]):
            raise ValueError("Timing input changed: rerun pilot")
    model=stream.make_stream(model_dir)
    baseline=torch.load(basefile,map_location="cpu",weights_only=False)
    check_key=p4.sha_obj(dict(rows=[(r["text"],r["ids"],r["pos_id"],r["neg_id"]) for r in rows],tl=[24]))
    if (baseline["key"]!=check_key or baseline["model"]!=p4.PARENT or set(baseline["act"])!={24}):
        raise ValueError("Historical parent baseline incompatible")
    for cls in ("pos","neg"):
        if sum(float(m)>0 for r,m in zip(rows,baseline["margin_base"]) if r["cls"]==cls)<7:
            raise ValueError("Baseline FIT gate failed")
    idx=[i for i,r in enumerate(rows) if r["cls"]=="neg"]
    p4.guard(cfg)
    # New target layers need exact full-pass baseline neuron activations.
    extra,base_seconds=p4.get_base(cfg,model,"parent","sentiment",rows,[25,26])
    if not torch.allclose(baseline["margin_base"],extra["margin_base"],rtol=0,atol=1e-4):
        raise ValueError("New and historical baseline margins differ")
    for addr in plan:
        if addr in units: continue
        p4.guard(cfg)
        tick=time.monotonic()
        layer,neuron=map(int,re.fullmatch(r"L(\d+)N(\d+)",addr).groups())
        base=baseline if layer==24 else extra
        index=torch.tensor(idx)
        with torch.inference_mode():
            col=model.W.get(f"model.layers.{layer}.mlp.down_proj.weight")[:,neuron].clone()
            q=p4.readout(model,base,index)
            delta=-base["act"][layer][index,neuron,None]*col[None]
            res=p4.run_decomp(model,base,layer,[delta],idx,q,neurons=False,first_order=False)
        effects=res["d"][0].astype(float).tolist()
        if len(effects)!=10 or not all(map(math.isfinite,effects)): raise ValueError("Invalid candidate intervention")
        unit=dict(key=key,address=addr, blocks=blocks,effects=effects,mean=statistics.mean(effects),
                  seconds=time.monotonic()-tick,kv_check_rel=res["kv_check_rel"],**p4.proc_stats())
        p4.jdump(cfg.units/(addr+".json"),unit)
        units[addr]=unit
        elapsed=[u["seconds"] for u in units.values()]
        p4.log(cfg,f'{len(units)}/{len(names)} ({len(units)/len(names):.1%}), ETA {statistics.mean(elapsed)*(len(names)-len(units))/60:.1f} min')
    if mode=="pilot":
        pes=[units[candidates[l][0]] for l in LAYERS]
        p4.jdump(provenance,dict(key=key,base_digest=digest(extra_file),pilot_units={u["address"]:digest(cfg.units/(u["address"]+".json")) for u in pes}))
        spu=max(row["seconds"] for row in pes)
        if not check("P4-source-"+key,OUT,spu,len(names),LIMIT_H,units_done=len(units)):
            raise SystemExit(3)
    else:
        ranking=rank(candidates,{a:u["effects"] for a,u in units.items()})
        p4.jdump(OUT/"selection.json",{l:["sentiment__neg__"+a for a in v] for l,v in ranking.items()})
        p4.jdump(OUT/"result.json",dict(key=key,model=p4.PARENT, class_name="neg",chosen=ranking,
                                      n_units=len(units),n_blocks=len(blocks),baseline_seconds=base_seconds))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("pilot","full"))
    args=parser.parse_args()
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/"worker.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main(args.mode)

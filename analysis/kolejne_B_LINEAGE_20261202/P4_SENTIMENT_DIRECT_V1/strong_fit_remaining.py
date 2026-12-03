"""Ten-block Yi-6B FIT matching for the remaining eleven frozen sources."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import time
import numpy as np
from matched_fit import NoMatch, layer_features, match_layer

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[2]
TAG="freeze/p4-sentiment-direct-controls/20261202"
FIRST="L24N2454"
FIRST_COMMIT="a546ac768e34e5518f399a4f630f5207a3187467"
OUT=HERE/"strong_fit_remaining"
BUDGET_H=1.0


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    with path.open("rb") as fd:
        return hashlib.file_digest(fd,"sha256").hexdigest()


def coordinates(addr):
    match=re.fullmatch(r"L(24|25|26)N([0-9]+)",addr)
    if not match: raise ValueError(f"Unknown source {addr}")
    return tuple(map(int,match.groups()))


def schedule():
    selection=read(HERE/"parent_screen/result.json")["chosen"]
    names=[a for l in (24,25,26) for a in selection[str(l)]]
    if len(set(names))!=12 or any(len(selection[str(l)])!=4 or any(coordinates(a)[0]!=l for a in selection[str(l)]) for l in (24,25,26)):
        raise ValueError("Invalid frozen selection")
    if names[0]!=FIRST: raise ValueError("First completed source changed")
    return names[1:]


def pilot_order(names):
    return [next(a for a in names if coordinates(a)[0]==layer) for layer in (24,25,26)]


def check_frozen(names):
    folder=HERE.relative_to(LAB)
    files=["PROTOKOL_KONTROLI_LINEAGE_V1.md","parent_screen/result.json","parent_screen/identity.json",
           "parent_screen/selection.json","parent_screen/pilot_inputs.json","source_inventory.json"]
    files.extend("parent_screen/units/"+a+".json" for a in [FIRST,*names])
    subprocess.run(["git","diff","--quiet",TAG,"--",*[str(folder/f) for f in files]],cwd=LAB,check=True)
    subprocess.run(["git","diff","--quiet",FIRST_COMMIT,"--",str(folder/"strong_fit_first/result.json")],cwd=LAB,check=True)
    actual=read(HERE/"strong_fit_first/result.json")
    if actual["source"]!=FIRST or actual["status"]!="MATCHED_FIT": raise ValueError("First source receipt missing")


def validate_arrays(features,scores,sham,abl,n,ff,hidden):
    if (features.shape!=(ff,4) or scores.shape!=(ff,) or sham.shape!=(n,hidden) or abl.shape!=sham.shape
        or not all(np.isfinite(arr).all() for arr in (features,scores,sham,abl))):
        raise ValueError("Invalid layer checkpoint")


def validated_time(seconds,layer_seconds):
    if not (math.isfinite(seconds) and math.isfinite(layer_seconds) and 0<layer_seconds<=seconds):
        raise ValueError("Invalid source timing")
    return seconds


def verified_gate(gate,key,times,n_sources):
    if gate["state"]!="PASS" or gate["name"]!="P4-remaining-"+key: raise ValueError("Pilot not passed")
    seconds=max(times)
    eta=seconds*(n_sources-len(times))/3600
    if (gate["limit_h"]!=BUDGET_H or gate["threshold_h"]!=BUDGET_H*1.5 or gate["units_done"]!=len(times)
        or gate["units_left"]!=n_sources-len(times) or gate["fixed_s"]!=0 or gate["sec_per_unit"]!=seconds
        or not math.isfinite(eta) or eta>BUDGET_H*1.5 or gate["eta_h"]!=round(eta,2)):
        raise ValueError("Pilot ETA or frozen pilot gate inconsistent")


def run_source(source,rows,idx,model,base,out,key,p4,torch):
    layer0,neuron=coordinates(source)
    expected=read(HERE/"parent_screen/units"/(source+".json"))
    if expected["address"]!=source or expected["blocks"]!=[rows[i]["block"] for i in idx]:
        raise ValueError("FIT unit identity changed")
    cfg=p4.Cfg(out,{},None,[],roles=("parent",))
    index=torch.tensor(idx)
    q=p4.readout(model,base,index)
    col=model.W.get(f"model.layers.{layer0}.mlp.down_proj.weight")[:,neuron].clone()
    sham=base["hin"][layer0+1][index].clone(); abl=sham-base["act"][layer0][index,neuron,None]*col[None]
    local={raw:i for i,raw in enumerate(idx)}
    stats={}; previous=key; elapsed=0.0
    for layer in range(layer0+1,model.L):
        if (OUT/"STOP").exists(): raise ValueError("Shared FIT STOP")
        p4.guard(cfg)
        path=out/f"L{layer}.npz"
        if path.exists():
            with np.load(path,allow_pickle=False) as rec:
                if str(rec["key"])!=key or str(rec["previous"])!=previous:
                    raise ValueError(f"Stale or noncontiguous checkpoint {path}")
                f,s,hs,ha=(rec[k] for k in ("features","scores","sham","abl"))
                validate_arrays(f,s,hs,ha,len(idx),model.ff,model.d)
                seconds=float(rec["seconds"])
                if not 0<seconds<math.inf: raise ValueError("Invalid saved timing")
                sham=torch.from_numpy(hs);abl=torch.from_numpy(ha)
        else:
            tick=time.monotonic(); model.load(layer)
            weights=model.layer.mlp.down_proj.weight
            acts=[torch.empty(len(idx),model.ff) for _ in range(2)]
            for t,original in base["by"].items():
                subset=[(i,local[r]) for i,r in enumerate(original) if r in local]
                if not subset: continue
                slots,positions=map(list,zip(*subset));k,v=base["kv"][layer][t]
                for state,act in zip((sham,abl),acts):
                    y,*_,a=p4.step_last_parts(model,state[positions],k[slots],v[slots],t)
                    state[positions]=y;act[positions]=a
            ref=(base["hin"][layer+1] if layer+1<model.L else base["hfin"])[index]
            gap=float((sham-ref).abs().max())
            if not math.isfinite(gap) or gap>p4.TOL*(1+float(ref.abs().max())): raise ValueError("Base/KV mismatch")
            f,s=layer_features(acts[0].numpy(),acts[1].numpy(),weights.numpy(),q.numpy())
            validate_arrays(f,s,sham.numpy(),abl.numpy(),len(idx),model.ff,model.d)
            seconds=time.monotonic()-tick
            temp=path.with_suffix(".tmp")
            with temp.open("wb") as fd: np.savez(fd,key=key,previous=previous,features=f,scores=s,sham=sham.numpy(),
                                                   abl=abl.numpy(),gap=gap,seconds=seconds)
            temp.replace(path)
        elapsed+=seconds; previous=digest(path); stats[layer]=(f,s)
        done=layer-layer0; total=model.L-layer0-1
        print(f"{source} {done}/{total} layers, {done/total:.0%}, ETA {elapsed*(total-done)/done:.1f}s",flush=True)
    margin=model.margin(abl,base["du"][index])-base["margin_base"][index]
    parity=float(np.max(abs(margin.numpy()-np.asarray(expected["effects"]))))
    if not math.isfinite(parity) or parity>1e-4: raise ValueError(f"Source ablation parity {parity}")
    best=sorted(((l,j,float(v)) for l,(_,scores) in stats.items() for j,v in enumerate(scores)),
                key=lambda x:(-abs(x[2]),x[0],x[1]))[:5]
    summary=dict(key=key,source=source,blocks=expected["blocks"],top5=best,prediction_sign=int(np.sign(sum(x[2] for x in best))),
                 source_parity=parity,terminal_layer_digest=previous,layer_seconds=elapsed,**p4.proc_stats())
    matches=[]
    for layer in sorted({x[0] for x in best}):
        try: matches.extend(match_layer(source,layer,stats[layer][0],[j for l,j,_ in best if l==layer]))
        except NoMatch as exc:
            summary.update(status="STOP_MATCH",failed_layer=layer,reason=str(exc))
            break
    else:summary.update(status="MATCHED_FIT",matches=matches)
    p4.jdump(out/"result.json",summary)
    return summary


def main(mode):
    names=schedule();check_frozen(names)
    if mode=="check":
        print(json.dumps(dict(parent="Yi-6B",blocks=10,remaining=names,pilot=pilot_order(names),initial=FIRST)))
        return
    import torch
    from strong_fit_first import parent_context,p4,stream
    from tools.pilot_gate import check
    from screen_parent import load
    p4.lowprio();p4.install_nommap()
    rows,idx,model_path,base24,first_unit=parent_context()
    extra=HERE/"parent_screen/cache/Yi-6B_PRED_sentiment.pt"
    base_id=digest(extra)
    if load(HERE/"parent_screen/pilot_inputs.json")["base_digest"]!=base_id:raise ValueError("L25/26 cache differs from pilot")
    first_digest=digest(HERE/"strong_fit_first/result.json")
    key=p4.sha_obj(dict(screen=first_unit["key"],first_result=first_digest,base=base_id,sources=names,
                        code=[digest(Path(__file__)),digest(HERE/"strong_fit_first.py"),digest(HERE/"matched_fit.py")]))
    base_other=torch.load(extra,map_location="cpu",weights_only=False)
    if set(base_other["act"])!={25,26} or base_other["model"]!=p4.PARENT:raise ValueError("Wrong baseline")
    if not torch.allclose(base24["margin_base"],base_other["margin_base"],rtol=0,atol=1e-4):raise ValueError("Baselines disagree")
    pilot=pilot_order(names)
    if mode=="full":
        gate=read(OUT/"PILOT.json"); receipt=read(OUT/"pilot_sources.json")
        if gate["state"]!="PASS" or gate["name"]!="P4-remaining-"+key or receipt["key"]!=key:
            raise ValueError("Matching pilot PASS is required")
        pilot_times=[]
        for a in pilot:
            rp=OUT/a/"result.json"
            if digest(rp)!=receipt["files"][a] or read(rp)["status"]!="MATCHED_FIT":
                raise ValueError("Invalid pilot source or cache; rerun pilot")
            time_path=OUT/a/"timing.json"
            if digest(time_path)!=receipt["timings"][a]: raise ValueError("Pilot timing changed")
            timing=read(time_path); result=read(rp)
            if timing["key"]!=result["key"] or timing["terminal"]!=result["terminal_layer_digest"]:
                raise ValueError("Pilot timing not bound to layer chain")
            pilot_times.append(validated_time(timing["seconds"],result["layer_seconds"]))
            chain=key+"|"+a
            for l in range(coordinates(a)[0]+1,32):
                path=OUT/a/f"L{l}.npz"
                with np.load(path,allow_pickle=False) as z:
                    if str(z["previous"])!=chain or str(z["key"])!=key+"|"+a:raise ValueError("Incomplete pilot chain")
                chain=digest(path)
            if chain!=read(rp)["terminal_layer_digest"]:raise ValueError("Pilot chain changed")
        verified_gate(gate,key,pilot_times,len(names))
    model=stream.make_stream(model_path)
    records={};times=[]
    plan=pilot if mode=="pilot" else names
    for a in plan:
        if mode=="full" and a in pilot:
            records[a]=read(OUT/a/"result.json")
            continue
        if (OUT/"STOP").exists():raise ValueError("Shared FIT STOP")
        had_layers=any((OUT/a).glob("L*.npz"))
        start=time.monotonic(); layer,_=coordinates(a)
        rec=run_source(a,rows,idx,model,base24 if layer==24 else base_other,OUT/a,key+"|"+a,p4,torch)
        records[a]=rec
        # Preserve total timing from first completion on resumed pilots (includes matching and writes).
        timing=OUT/a/"timing.json"
        if timing.exists():
            saved=read(timing)
            if saved["key"]!=rec["key"] or saved["terminal"]!=rec["terminal_layer_digest"]:
                raise ValueError("Timing provenance changed")
            times.append(validated_time(saved["seconds"],rec["layer_seconds"]))
        else:
            sec=time.monotonic()-start
            if had_layers: sec+=rec["layer_seconds"]  # Conservative allowance when a partial pilot resumed.
            p4.jdump(timing,dict(key=rec["key"],terminal=rec["terminal_layer_digest"],seconds=sec))
            times.append(validated_time(sec,rec["layer_seconds"]))
        print(f"{a} {rec['status']}; {len(records)}/{len(plan)} sources",flush=True)
    if mode=="pilot":
        p4.jdump(OUT/"pilot_sources.json",dict(key=key,files={a:digest(OUT/a/"result.json") for a in pilot},
                                          timings={a:digest(OUT/a/"timing.json") for a in pilot}))
        if not check("P4-remaining-"+key,OUT,max(times),len(names),BUDGET_H,units_done=len(pilot)): raise SystemExit(3)
        if any(r["status"]!="MATCHED_FIT" for r in records.values()):raise SystemExit("STOP_MATCH: full control comparison blocked")
    else:
        p4.jdump(OUT/"summary.json",dict(key=key,first_source=FIRST,first_result_digest=first_digest,results={a:r["status"] for a,r in records.items()},
                                        all_12_matched=all(r["status"]=="MATCHED_FIT" for r in records.values())))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("check","pilot","full"))
    args=parser.parse_args()
    if args.mode=="check":main("check")
    else:
        import msvcrt,torch
        OUT.mkdir(exist_ok=True)
        with (OUT/"worker.lock").open("a+b") as lock,torch.inference_mode():
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            main(args.mode)

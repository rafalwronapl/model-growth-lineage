"""Representative resource calibration only. This entry point accepts no prospective dataset."""
import argparse
import json
import math
import os
from pathlib import Path
import time
import numpy as np
import torch

from strong_fit_first import HERE,p4,stream
from strong_fit_all_arms_v2 import physical
from strong_geometry import geometry_controls
from screen_parent import load,digest
from build_fixed_interventions import main as verify_manifest
from p4_cost_model import batch_indices,estimate

OUT=HERE/"cost_fit_eight"
DEPTHS=(24,25,26)
CHUNK_BLOCKS=8


def advance(model,state,q,k,v,t,role,source,pl,targets):
    arms=state.shape[0]
    y,_,att,mlp,act=p4.step_last_parts(model,state,k.repeat(arms,1,1),v.repeat(arms,1,1),t)
    module=model.layer.mlp.down_proj; w=module.weight
    if module.bias is not None:raise ValueError("Expected linear down_proj")
    profiles=[1,16,17,18,19,20] if role=="child" else [1,2,3,4,5,6]
    saved={"source_profile":((act[profiles]-act[0])*(q@w)[0]).numpy()}
    if role=="parent" or not targets:return y,saved
    ids=[m[0] for m in targets]
    assigns={2:ids,13:ids}
    for arm in range(5):assigns[3+arm]=[m[1][arm] for m in targets]
    original=y.clone()
    for arm,coords in assigns.items():
        changed,explicit=physical(act[arm],act[0],w,coords)
        delta=module(changed-act[arm]); y[arm]=original[arm]+delta
        individual=(act[0,coords]-act[arm,coords])[:,None]*w[:,coords].T
        saved[f"a{arm}_coords"]=np.asarray(coords)
        saved[f"a{arm}_individual"]=individual.numpy()
        saved[f"a{arm}_write"]=delta.numpy()
        saved[f"a{arm}_norm"]=individual.double().norm(dim=1).numpy()
        saved[f"a{arm}_direct"]=(individual.double()@q[0].double()).numpy()
        independent=module(changed)-module(act[arm])
        saved[f"a{arm}_full_difference"]=independent.numpy()
        if arm==2:
            actual=delta
            column_sum=explicit
            if (actual-independent).abs().max()>1e-4:raise ValueError("Physical write differs")
    ghosts,_=geometry_controls(actual[None],q,pl,source)
    for j,g in enumerate(ghosts):
        v64=g[0].double();e=column_sum.double();r=e.norm()
        if abs(v64.norm()-r)>1e-7+1e-5*r or abs((q.double()*(v64-e)).sum())>1e-7+1e-5*q.double().norm()*r:
            raise ValueError("Explicit geometry mismatch")
        y[8+j]+=g[0]
    saved["ghosts"]=torch.cat(ghosts).numpy();saved["column_sum"]=column_sum.numpy()
    changed,_=physical(act[15],act[0],w,ids)
    y[15]=(state[15]+att[15])+module(changed)
    sham,_=physical(act[14],act[14],w,ids)
    y[14]=original[14]+module(sham-act[14])
    return y,saved


def run_source(model,base,rows,role,cell,folder,key,cfg):
    source=cell["source"]; source_layer=cell[role+"_layer"]; neuron=cell["neuron"]
    neg=[i for i,r in enumerate(rows) if r["cls"]=="neg"]; n=len(neg)
    if n!=CHUNK_BLOCKS:raise ValueError("Pilot chunk size mismatch")
    index=torch.tensor(neg);q=p4.readout(model,base,index)
    col=model.W.get(f"model.layers.{source_layer}.mlp.down_proj.weight")[:,neuron].clone()
    delta=-base["act"][source_layer][index,neuron,None]*col[None]
    ghosts,_=geometry_controls(delta,q,cell["parent_layer"],source,True)
    arms=21 if role=="child" else 7
    state=base["hin"][source_layer+1][index].unsqueeze(1).repeat(1,arms,1)
    if role=="child":
        state[:,1:13]+=delta[:,None];state[:,14:16]+=delta[:,None];offset=16
    else:
        state[:,1]+=delta;offset=2
    for j,g in enumerate(ghosts):state[:,offset+j]+=g
    folder.mkdir(exist_ok=True)
    source_file=folder/"source.npz"
    source_values=dict(key=np.array(key),blocks=np.array([rows[i]["block"] for i in neg]),q=q.numpy(),delta=delta.numpy(),ghosts=torch.stack(ghosts).numpy())
    if source_file.exists():
        with np.load(source_file,allow_pickle=False) as rec:
            if any(not np.array_equal(rec[k],v) for k,v in source_values.items()):raise ValueError("Stale source unit")
    else:
        tmp=source_file.with_suffix(".tmp")
        with tmp.open("wb") as fd:np.savez(fd,**source_values)
        tmp.replace(source_file)
    elapsed=0.; layers=model.L-source_layer-1; previous=digest(source_file)
    for layer in range(source_layer+1,model.L):
        if (OUT/"STOP").exists():raise ValueError("Shared FIT STOP")
        p4.guard(cfg)
        file=folder/f"L{layer}.npz"
        if file.exists():
            with np.load(file,allow_pickle=False) as rec:
                if str(rec["key"])!=key or str(rec["previous"])!=previous:raise ValueError("Stale layer")
                state=torch.from_numpy(rec["state"]);secs=float(rec["seconds"])
                if state.shape!=(n,arms,model.d) or not torch.isfinite(state).all() or not math.isfinite(secs) or secs<=0:raise ValueError("Invalid saved state")
        else:
            tick=time.monotonic(); model.load(layer)
            selected=[(t["neuron"],[group[j]["neuron"] for group in cell["control_arms"]])
                      for j,t in enumerate(cell["targets"]) if t[role+"_layer"]==layer]
            arrays={}
            for b,i in enumerate(neg):
                T=len(rows[i]["ids"]);j=base["by"][T].index(i); k,v=base["kv"][layer][T]
                parent_layer=layer-(16 if role=="child" else 0)
                state[b],saved=advance(model,state[b],q[b:b+1],k[j:j+1],v[j:j+1],T,role,source,parent_layer,selected)
                for name,val in saved.items():arrays[f"b{b}_{name}"]=val
            ref=(base["hin"][layer+1] if layer+1<model.L else base["hfin"])[index]
            if not torch.isfinite(state).all() or (state[:,0]-ref).abs().max()>p4.TOL*(1+ref.abs().max()):raise ValueError("Sham path differs")
            if not all(np.isfinite(v).all() for v in arrays.values()):raise ValueError("Nonfinite recorded profiles")
            tmp=file.with_suffix(".tmp")
            with tmp.open("wb") as fd:np.savez(fd,key=key,previous=previous,state=state.numpy(),seconds=time.monotonic()-tick,**arrays)
            tmp.replace(file);secs=time.monotonic()-tick
        previous=digest(file);elapsed+=secs
        done=layer-source_layer
        print(f"{role} {source} {done}/{layers} layers ({done/layers:.0%}), ETA {elapsed*(layers-done)/done:.1f}s",flush=True)
    margins=torch.stack([model.margin(state[b],base["du"][i].repeat(arms,1)) for b,i in enumerate(neg)]).numpy()
    if not np.isfinite(margins).all():raise ValueError("Nonfinite margins")
    ref=base["margin_base"][index].numpy()
    if not np.isfinite(ref).all():raise ValueError("Nonfinite baseline reference")
    errors=[float(max(abs(margins[:,0]-ref)))]
    if role=="child":
        errors.extend(float(max(abs(margins[:,a]-margins[:,b]))) for a,b in ((0,13),(1,14),(2,15)))
    if source=="L24N2454":
        prior=load(HERE/("child_fit_one_block" if role=="child" else "strong_fit_all_arms_v2")/"result.json")
        prev=np.asarray(prior["margins"])
        comparable=prev if role=="child" else prev[[0,1,16,17,18,19,20]]
        if comparable.shape!=(arms,) or not np.isfinite(comparable).all():raise ValueError("Invalid bookmobile reference")
        errors.append(float(max(abs(margins[0]-comparable))))
    if not np.isfinite(errors).all() or max(errors)>1e-4:raise ValueError(f"Final parity {errors}")
    return dict(blocks=[rows[i]["block"] for i in neg],margins=margins,checks=errors,terminal_layer_digest=previous,
                layer_seconds=elapsed,**p4.proc_stats())


def main(role):
    p4.lowprio();p4.install_nommap(); verify_manifest()
    from atlas import decomp_pron as DP
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    tic=time.monotonic()
    allrows=load(HERE/"parent_screen/identity.json")["rows"]
    rows=[allrows[i] for i in batch_indices(allrows)]
    directory=OUT/role;directory.mkdir(exist_ok=True)
    model_path=p4.ROOT/"models"/(p4.PARENT if role=="parent" else p4.CHILD)
    cfg=p4.Cfg(directory,{role:model_path},None,[],roles=(role,))
    if (OUT/"STOP").exists():raise ValueError("Shared FIT STOP")
    p4.guard(cfg)
    shim=Shim(AutoTokenizer.from_pretrained(model_path,local_files_only=True))
    for row in rows:
        words=(" positive"," negative") if row["cls"]=="pos" else (" negative"," positive")
        if shim.ids([row["text"]])[0]!=row["ids"] or [shim.token_id(w) for w in words]!=[row["pos_id"],row["neg_id"]]:
            raise ValueError("FIT input differs between tokenizers")
    weights={}
    for path in sorted(model_path.glob("*.safetensors")):
        st=path.stat(); weights[path.name]=[st.st_size,st.st_mtime_ns,(model_path/".cache/huggingface/download"/(path.name+".metadata")).read_text().splitlines()[:2]]
    if not weights:raise ValueError("Missing model weights")
    key=p4.sha_obj(dict(data=rows,role=role,weights=weights,fixed=digest(HERE/"fixed_interventions.json"),code=[
        digest(p) for p in (Path(__file__),HERE/"p4_cost_model.py",HERE/"strong_geometry.py",HERE/"strong_fit_all_arms_v2.py",Path(DP.__file__),Path(p4.__file__),Path(stream.__file__))]))
    mark=directory/"identity.json"
    if mark.exists() and load(mark)["key"]!=key: raise ValueError("Changed cost pilot identity")
    if not mark.exists():p4.jdump(mark,dict(key=key,rows=rows,role=role))
    model=stream.make_stream(model_path);offset=16 if role=="child" else 0
    base,base_fresh=p4.get_base(cfg,model,role,"historical_cost_FIT",rows,[l+offset for l in DEPTHS])
    base_path=cfg.cache/f'{model_path.name}_{p4.SPLIT[role]}_historical_cost_FIT.pt'
    base_sha=digest(base_path);bt=directory/"base_timing.json"
    if base_fresh:
        p4.jdump(bt,dict(key=key,sha=base_sha,seconds=base_fresh))
    if not bt.exists():
        # base_pass preserves its actual computation time in the atomically saved cache.
        # Measure a fresh serialization separately to account for the original final save.
        import tempfile
        compute_s=float(base["seconds"])
        if not math.isfinite(compute_s) or compute_s<=0:raise ValueError("Invalid computation time in baseline")
        clock=time.monotonic()
        with tempfile.TemporaryFile(dir=directory) as fd:
            torch.save(base,fd);fd.flush();os.fsync(fd.fileno())
        recovery_s=time.monotonic()-clock
        p4.jdump(bt,dict(key=key,sha=base_sha,seconds=compute_s+recovery_s,
                         recovered_from="validated cached compute duration plus remeasured serialization",serialization_seconds=recovery_s))
    brec=load(bt)
    if brec["key"]!=key or brec["sha"]!=base_sha or not math.isfinite(brec["seconds"]) or brec["seconds"]<=0: raise ValueError("Invalid baseline timing")
    cells=load(HERE/"fixed_interventions.json")["cells"]
    times={};sizes={};peaks=[]
    for depth in DEPTHS:
        cell=next(c for c in cells if c["parent_layer"]==depth)
        folder=directory/cell["source"];clock=time.monotonic()
        partial=folder.exists() and any(folder.glob("L*.npz"))
        result=run_source(model,base,rows,role,cell,folder,key+"|"+cell["source"]+"|"+base_sha,cfg)
        record=folder/"result.json"
        if record.exists():
            old=load(record)
            if old["terminal_layer_digest"]!=result["terminal_layer_digest"]:raise ValueError("Terminal cache differs")
            cost=old["cost_seconds"]
        else:
            cost=time.monotonic()-clock+(result["layer_seconds"] if partial else 0)
            p4.jdump(record,result|dict(cost_seconds=cost))
        if not math.isfinite(cost) or cost<result["layer_seconds"]*.99: raise ValueError("Invalid timing")
        times[str(depth)]=cost;sizes[str(depth)]=sum(x.stat().st_size for x in folder.glob("*") if x.is_file());peaks.append(result["peak_gib"])
    p4.jdump(directory/"cost.json",dict(key=key,base_seconds=brec["seconds"],base_bytes=base_path.stat().st_size,source_seconds=times,source_bytes=sizes,
                                        peak_gib=max(peaks),wall_seconds=time.monotonic()-tic))
    print(role,"cost complete",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("role",choices=("parent","child","summary"));args=parser.parse_args()
    if args.role=="summary":
        records={r:load(OUT/r/"cost.json") for r in ("parent","child")}
        hrs=estimate(records)
        projected_bytes=sum(4*(r["base_bytes"]+4*sum(r["source_bytes"].values())) for r in records.values())
        p4.jdump(OUT/"summary.json",dict(role_hours=hrs,total_hours=sum(hrs.values()),projected_bytes=projected_bytes,
                          scope="FIT-only cost projection for four 8-block chunks per role; excludes final analysis and setup"))
    else:
        import msvcrt
        OUT.mkdir(exist_ok=True)
        with (OUT/"worker.lock").open("a+b") as lock,torch.inference_mode():
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            main(args.role)

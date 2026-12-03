"""One fixed FIT block of the parent model, only when all frozen donors exist."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from strong_fit_first import HERE,OUT,SOURCE,parent_context,p4,stream
from strong_geometry import geometry_controls
from screen_parent import digest,load

PILOT=HERE/"strong_fit_all_arms_v2"
N_ARMS=21


def physical(act,base,columns,ids):
    """Apply genuine coordinate replacement and independently return its residual write."""
    changed=act.clone()
    if not ids: return changed,torch.zeros(columns.shape[0],dtype=act.dtype)
    changed[ids]=base[ids]
    return changed,columns[:,ids]@(base[ids]-act[ids])


def main():
    start=time.monotonic()
    p4.lowprio();p4.install_nommap()
    design=load(OUT/"result.json")
    if design["status"]!="MATCHED_FIT": raise ValueError("Frozen real-neuron matching gate is closed")
    rows,idx,model_path,base,expected=parent_context()
    if design["source"]!=SOURCE or design["blocks"]!=expected["blocks"]: raise ValueError("Invalid source or FIT blocks")
    key=p4.sha_obj(dict(design=digest(OUT/"result.json"),implementation=[digest(Path(__file__)),digest(HERE/"strong_geometry.py"),
                        digest(HERE/"strong_fit_first.py"),digest(HERE/"matched_fit.py")],screen=expected["key"]))
    cfg=p4.Cfg(PILOT,{"parent":model_path},None,[],roles=("parent",))
    p4.guard(cfg)
    model=stream.make_stream(model_path)
    i=idx[0]
    q=p4.readout(model,base,torch.tensor([i]))
    w=model.W.get("model.layers.24.mlp.down_proj.weight")[:,2454]
    delta=-base["act"][24][i,2454]*w
    source_null,source_audit=geometry_controls(delta[None],q,24,SOURCE,True)
    h=base["hin"][25][i].repeat(N_ARMS,1)
    h[1:13]+=delta; h[14:16]+=delta
    for k in range(5): h[16+k]+=source_null[k][0]
    source_path=PILOT/"source_vectors.npz"
    source_arrays=dict(key=np.array(key), source=np.array(SOURCE), layer=np.array(24), neuron=np.array(2454),
                       q=q.numpy(),source_delta=delta.numpy(),source_null=torch.cat(source_null).numpy())
    if source_path.exists():
        with np.load(source_path,allow_pickle=False) as rec:
            if any(not np.array_equal(rec[k],v) for k,v in source_arrays.items()):
                raise ValueError("Source vector provenance changed")
    else:
        tmp=source_path.with_suffix(".tmp")
        with tmp.open("wb") as fd: np.savez(fd,**source_arrays)
        tmp.replace(source_path)
    saved=[]
    T=len(rows[i]["ids"]); slot=base["by"][T].index(i)
    for layer in range(25,model.L):
        file=PILOT/f"L{layer}.npz"
        if file.exists():
            with np.load(file,allow_pickle=False) as rec:
                if str(rec["key"])!=key: raise ValueError(f"Stale {file}")
                h=torch.from_numpy(rec["state"]);saved.append(json.loads(str(rec["receipt"])))
            continue
        p4.guard(cfg); model.load(layer)
        kb,vb=base["kv"][layer][T]
        y,_,attention,mlp,act=p4.step_last_parts(model,h,kb[slot:slot+1].repeat(N_ARMS,1,1),
                                         vb[slot:slot+1].repeat(N_ARMS,1,1),T)
        frame=dict(layer=layer)
        W=model.layer.mlp.down_proj.weight
        readout_projection=(q@W)[0]
        profile_arms=[1,16,17,18,19,20]
        vectors=dict(q=q.numpy(),source_profile_arms=np.asarray(profile_arms),
                     source_profile=((act[profile_arms]-act[0])*readout_projection).numpy())
        matches=[m for m in design["matches"] if m["layer"]==layer]
        if matches:
            layer_module=model.layer.mlp.down_proj
            if layer_module.bias is not None: raise ValueError("Stable write requires linear down_proj without bias")
            W=layer_module.weight
            ids=[m["target"] for m in matches]
            assignments={2:ids,13:ids}
            for k in range(5): assignments[3+k]=[m["donors"][k]["neuron"] for m in matches]
            original=y.clone()
            for arm,coords in assignments.items():
                changed,write=physical(act[arm],act[0],W,coords)
                # Re-evaluate the actual altered MLP output (all unmasked coordinates unchanged).
                # Project the *physical coordinate difference* once. Subtracting separately
                # rounded full MLP projections introduced additive noise in the first FIT.
                applied_write=layer_module(changed-act[arm])
                y[arm]=original[arm]+applied_write
                individual=(act[0,coords]-act[arm,coords])[:,None]*W[:,coords].T
                vectors[f"arm_{arm}_coords"]=np.asarray(coords)
                vectors[f"arm_{arm}_individual"]=individual.numpy()
                vectors[f"arm_{arm}_applied_mlp_delta"]=applied_write.numpy()
                vectors[f"arm_{arm}_independent_full_difference"]=(layer_module(changed)-layer_module(act[arm])).numpy()
                vectors[f"arm_{arm}_individual_norm"]=individual.double().norm(dim=1).numpy()
                vectors[f"arm_{arm}_individual_direct"]=(individual.double()@q[0].double()).numpy()
                if arm==2:
                    target_write=write
                    parity=(y[arm]-(original[arm]+write)).abs().max().item()
                    if parity>1e-4: raise ValueError("Physical write and coordinate replacement differ")
                    physical_target=applied_write
                    if (applied_write-(layer_module(changed)-layer_module(act[arm]))).abs().max()>1e-4:
                        raise ValueError("Same-shape full replacement parity failed")
                    frame.update(ids=ids,target_write=write.tolist(),physical_error=parity)
            ghosts,checks=geometry_controls(physical_target[None],q,layer,SOURCE)
            # The applied write and the independent sum of columns must both satisfy
            # the preregistered norm and signed direct-readout constraints.
            for ghost in ghosts:
                projected=ghost[0].double()
                explicit=target_write.double()
                r=explicit.norm()
                if (abs(projected.norm()-r)>1e-7+1e-5*r or
                    abs((q[0].double()*(projected-explicit)).sum())>1e-7+1e-5*q.double().norm()*r):
                    raise ValueError("Independent column-sum geometry failed")
            vectors["geometry_target_delta"]=target_write.numpy()
            vectors["geometry_applied_vectors"]=torch.cat(ghosts).numpy()
            for k,ghost in enumerate(ghosts): y[8+k]+=ghost[0]
            # Independent physical forward on arm 15's OWN incoming state.
            physical_input,_=physical(act[15],act[0],W,ids)
            y[15]=(h[15]+attention[15])+layer_module(physical_input)
            # Actual same-value sham at the same target coordinates during source ablation.
            changed,_=physical(act[14],act[14],W,ids)
            y[14]=original[14]+layer_module(changed-act[14])
            r2=target_write.double().square().sum().item()
            a=(q.double()*target_write.double()).sum().item()
            q2=q.double().square().sum().item()
            frame.update(checks=checks,norm=r2**0.5,signed_write=a,
                         orthogonal_power=max(0.,1-a*a/(q2*r2)) if q2*r2 else None)
        h=y
        reference=(base["hin"][layer+1] if layer+1<model.L else base["hfin"])[i]
        if (h[0]-reference).abs().max()>p4.TOL*(1+reference.abs().max()): raise ValueError("Sham path differs")
        tmp=file.with_suffix(".tmp")
        with tmp.open("wb") as fd: np.savez(fd,key=key,state=h.numpy(),receipt=json.dumps(frame),**vectors)
        tmp.replace(file);saved.append(frame)
        print(f'{layer-24}/{model.L-25} layers, {(layer-24)/(model.L-25):.0%}, ETA {(time.monotonic()-start)*(model.L-1-layer)/(layer-24):.1f}s',flush=True)
    margin=model.margin(h,base["du"][i].repeat(N_ARMS,1)).tolist()
    errors=[abs(margin[0]-float(base["margin_base"][i])),abs(margin[13]-margin[0]),abs(margin[14]-margin[1]),
            abs(margin[15]-margin[2]),abs(margin[1]-float(base["margin_base"][i])-expected["effects"][0])]
    if not np.isfinite(margin).all() or max(errors)>1e-4: raise ValueError(f"FIT all-arms parity {errors}")
    p4.jdump(PILOT/"result.json",dict(key=key,status="FIT_ONLY",block=rows[i]["block"],source=SOURCE,margins=margin,
            arm_order=["sham","source","target"]+[f"real_control_{n}" for n in range(5)]+
            [f"geometry_control_{n}" for n in range(5)]+["restoration_without_ablation","same_value","independent_physical_forward"]+
            [f"source_null_{n}" for n in range(5)],source_geometry=source_audit,checks=errors,
            layer_records=[r for r in saved if "checks" in r],seconds=time.monotonic()-start,**p4.proc_stats()))


if __name__=="__main__":
    import msvcrt
    PILOT.mkdir(exist_ok=True)
    with (PILOT/"worker.lock").open("a+b") as lock,torch.inference_mode():
        lock.seek(0); msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        main()

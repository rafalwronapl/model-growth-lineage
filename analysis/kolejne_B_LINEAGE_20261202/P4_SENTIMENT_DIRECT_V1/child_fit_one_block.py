"""Child calibration on the first historical FIT block only, using fixed parent controls."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from strong_fit_first import HERE,OUT,SOURCE,parent_context,p4,stream
from strong_geometry import geometry_controls
from screen_parent import digest,load

PILOT=HERE/"child_fit_one_block"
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
    from atlas import decomp_pron as DP
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    from build_fixed_interventions import main as verify_fixed
    verify_fixed()
    package=load(HERE/"fixed_interventions.json")
    cell=package["cells"][0]
    if cell["source"]!=SOURCE or cell["parent_layer"]!=24 or cell["child_layer"]!=40: raise ValueError("Wrong pilot source")
    matches=[]
    for i,t in enumerate(cell["targets"]):
        matches.append(dict(layer=t["child_layer"],target=t["neuron"],donors=[
            dict(neuron=arm[i]["neuron"]) for arm in cell["control_arms"]]))
    design=dict(matches=matches)
    identity=load(HERE/"parent_screen/identity.json")
    rows=identity["rows"]
    historical=HERE.parent/"P4_FIT_REVISED_READOUT"
    fit=load(historical/"pilot.json")
    blocks=fit["parent"]["blocks"]
    if blocks!=fit["child"]["blocks"] or len(set(blocks))!=10: raise ValueError("Historical FIT blocks differ")
    if [(r["block"],r["cls"]) for r in rows]!=[(b,c) for b in blocks for c in ("pos","neg")]:
        raise ValueError("Historical FIT layout mismatch")
    model_path=p4.ROOT/"models"/p4.CHILD
    shim=Shim(AutoTokenizer.from_pretrained(model_path,local_files_only=True))
    for r in rows:
        pos,neg=(" positive"," negative") if r["cls"]=="pos" else (" negative"," positive")
        if shim.ids([r["text"]])[0]!=r["ids"] or [shim.token_id(pos),shim.token_id(neg)]!=[r["pos_id"],r["neg_id"]]:
            raise ValueError("Child tokenizer incompatible")
    cfg=p4.Cfg(PILOT,{"child":model_path},None,[],roles=("child",))
    p4.guard(cfg)
    # This file's inherited role label TEST refers to the child; its contents are bound to the 20 FIT inputs above.
    base_path=historical/"cache"/"Yi-9B_TEST_sentiment.pt"
    base=torch.load(base_path,map_location="cpu",weights_only=False)
    base_key=p4.sha_obj(dict(rows=[(r["text"],r["ids"],r["pos_id"],r["neg_id"]) for r in rows],tl=[40]))
    if base["key"]!=base_key or base["model"]!=p4.CHILD or set(base["act"])!={40}: raise ValueError("Not the historical child FIT baseline")
    model_id={}
    for file in sorted(model_path.glob("*.safetensors")):
        stat=file.stat();meta=model_path/".cache/huggingface/download"/(file.name+".metadata")
        model_id[file.name]=[stat.st_size,stat.st_mtime_ns,meta.read_text().splitlines()[:2]]
    if not model_id: raise ValueError("Missing child model identity")
    key=p4.sha_obj(dict(package=digest(HERE/"fixed_interventions.json"),basis=digest(base_path),model=model_id,
                        rows=base_key,runner=digest(Path(__file__)),geometry=digest(HERE/"strong_geometry.py"),
                        imports=[digest(Path(p4.__file__)),digest(Path(stream.__file__)),digest(Path(DP.__file__))]))
    model=stream.make_stream(model_path)
    i=1
    if rows[i]["block"]!="bookmobile" or rows[i]["cls"]!="neg": raise ValueError("Unexpected calibration row")
    q=p4.readout(model,base,torch.tensor([i]))
    w=model.W.get("model.layers.40.mlp.down_proj.weight")[:,2454].clone()
    delta=-base["act"][40][i,2454]*w
    native_file=PILOT/"source_reference.json"
    if native_file.exists():
        native=load(native_file)
        if native["key"]!=key or not np.isfinite(native["effect"]): raise ValueError("Stale or nonfinite native reference")
    else:
        # Independent native one-row reference with the established run_group implementation.
        t=len(rows[i]["ids"]);j=base["by"][t].index(i)
        one=dict(by={t:[0]},hin={l:x[i:i+1] for l,x in base["hin"].items()},
                 hfin=base["hfin"][i:i+1],act={40:base["act"][40][i:i+1]},wcols={40:{2454:w}},
                 kv={l:{t:(blocks[t][0][j:j+1],blocks[t][1][j:j+1])} for l,blocks in base["kv"].items()},
                 du=base["du"][i:i+1],var_fin=base["var_fin"][i:i+1])
        reference,_=DP.run_group(model,one,[rows[i]],40,[("source",[(2454,1.)],False)],1024,p4.TOL)
        if tuple(reference.shape)!=(1,1) or not torch.isfinite(reference).all(): raise ValueError("Invalid native reference")
        native=dict(key=key,effect=float(reference[0,0]-base["margin_base"][i]))
        if not np.isfinite(native["effect"]): raise ValueError("Invalid native change")
        p4.jdump(native_file,native)
    expected=dict(effects=[native["effect"]])
    source_null,source_audit=geometry_controls(delta[None],q,24,SOURCE,True)
    h=base["hin"][41][i].repeat(N_ARMS,1)
    h[1:13]+=delta; h[14:16]+=delta
    for k in range(5): h[16+k]+=source_null[k][0]
    source_path=PILOT/"source_vectors.npz"
    source_arrays=dict(key=np.array(key), source=np.array(SOURCE), layer=np.array(40), neuron=np.array(2454),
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
    for layer in range(41,model.L):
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
            ghosts,checks=geometry_controls(physical_target[None],q,layer-16,SOURCE)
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
        print(f'{layer-40}/{model.L-41} layers, {(layer-40)/(model.L-41):.0%}, ETA {(time.monotonic()-start)*(model.L-1-layer)/(layer-40):.1f}s',flush=True)
    margin=model.margin(h,base["du"][i].repeat(N_ARMS,1)).tolist()
    errors=[abs(margin[0]-float(base["margin_base"][i])),abs(margin[13]-margin[0]),abs(margin[14]-margin[1]),
            abs(margin[15]-margin[2]),abs(margin[1]-float(base["margin_base"][i])-expected["effects"][0])]
    if not np.isfinite(margin).all() or not np.isfinite(errors).all() or max(errors)>1e-4: raise ValueError(f"FIT all-arms parity {errors}")
    p4.jdump(PILOT/"result.json",dict(key=key,status="FIT_ONLY",model=p4.CHILD,split="historical_FIT",block=rows[i]["block"],source=SOURCE,margins=margin,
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

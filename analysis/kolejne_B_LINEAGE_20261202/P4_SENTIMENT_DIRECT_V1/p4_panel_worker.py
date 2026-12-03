"""Prospective P4 panel worker. Launch only through the reviewed research_checks contract."""
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import numpy as np
import torch
from p4_cost_pilot import advance,CHUNK_BLOCKS,DEPTHS,p4,stream
from strong_geometry import geometry_controls
from screen_parent import load,digest

OUT=HERE/"prospective"

class Accounting:
    def __init__(self,schedule,path):
        self.allowed={op["id"] for op in schedule["operations"] if op["kind"]=="forward"}
        if len(self.allowed)!=len(schedule["operations"]):raise ValueError("Invalid schedule")
        self.base={k for k in self.allowed if not k.startswith("replay/")}
        self.reserve=self.allowed-self.base
        self.path=path
        self.seen=set()
        self.repeated=set()
        if path.exists():
            for line in path.read_text().splitlines():
                ticket,op=json.loads(line)
                self.accept(ticket,op)

    def accept(self,ticket,op):
        if ticket in self.seen or ticket not in self.allowed or op not in self.base:
            raise ValueError(f"Unknown or already consumed operation: {ticket}/{op}")
        if ticket!=op:
            if ticket!=f"replay/{len(self.repeated)}" or op not in self.seen or op in self.repeated:
                raise ValueError(f"Invalid or exhausted replay: {ticket}/{op}")
            self.repeated.add(op)
        self.seen.add(ticket)

    def spend(self,op):
        ticket=op if op not in self.seen else f"replay/{len(self.repeated)}"
        self.accept(ticket,op)
        with self.path.open("a",encoding="utf-8") as log:
            log.write(json.dumps([ticket,op])+"\n")
            log.flush()
            os.fsync(log.fileno())


def run_source(model,base,rows,role,cell,folder,key,cfg,account,chunk):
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
                account.spend(f"{role}/advance/chunk{chunk}/{source}/L{layer}/block{b}")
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
    if not np.isfinite(errors).all() or max(errors)>1e-4:raise ValueError(f"Final parity {errors}")
    return dict(blocks=[rows[i]["block"] for i in neg],margins=margins,checks=errors,terminal_layer_digest=previous,
                layer_seconds=elapsed,**p4.proc_stats())




def panel(role):
    raw=load(HERE/("parent_pred.json" if role=="parent" else "child_test.json"))
    blocks=[r["block"] for r in raw[::2]]
    if len(raw)!=64 or len(set(blocks))!=32: raise ValueError(f"{role}: expected 32 distinct paired blocks")
    if any(a["block"]!=b["block"] or [a["cls"],b["cls"]]!=["pos","neg"] for a,b in zip(raw[::2],raw[1::2])):
        raise ValueError("Invalid pair order")
    return raw


def seal(directory):
    files=sorted(p for p in directory.rglob("*") if p.is_file() and p.suffix in (".json",".npz",".pt"))
    return {"role":directory.name,"files":{str(p.relative_to(directory)).replace(chr(92),"/"):digest(p) for p in files}}


def check_role_complete(directory,cells):
    for chunk in range(4):
        folder=directory/f"chunk_{chunk}"
        if not (folder/"baseline.json").is_file():raise ValueError("Missing complete baseline")
        for cell in cells:
            if not (folder/cell["source"]/"result.json").is_file():raise ValueError("Incomplete source")


def save_once(file,record):
    if file.exists():
        if load(file)!=record:raise ValueError(f"Immutable receipt changed: {file}")
    else:p4.jdump(file,record)


def verify_external_models(inputs,models_root):
    for model_name,expected in inputs.items():
        folder=models_root/model_name
        members={p.name for p in folder.iterdir() if p.is_file()}
        if members!=set(expected):raise ValueError(f"{model_name} external file inventory differs")
        for name,value in expected.items():
            if digest(folder/name)!=value:raise ValueError(f"External model SHA256 mismatch: {model_name}/{name}")
    if set(inputs)!={p4.PARENT,p4.CHILD}:raise ValueError("Both model manifests required")


def identity(role,raw):
    from atlas.stream_redundancy import Shim
    from transformers import AutoTokenizer
    model_path=p4.ROOT/"models"/(p4.PARENT if role=="parent" else p4.CHILD)
    shim=Shim(AutoTokenizer.from_pretrained(model_path,local_files_only=True))
    rows=[]
    for r in raw:
        token_ids=shim.ids([r["text"]])[0]
        if (shim.token_id(r["correct"]),shim.token_id(r["wrong"]))!=(r["pos_id"],r["neg_id"]):raise ValueError("Readout identity")
        rows.append(dict(r,ids=token_ids))
    weights={p.name:[p.stat().st_size,p.stat().st_mtime_ns,(model_path/".cache/huggingface/download"/(p.name+".metadata")).read_text().splitlines()[:2]] for p in model_path.glob("*.safetensors")}
    if not weights:raise ValueError("Missing model weights")
    key=p4.sha_obj(dict(role=role,weights=weights,rows=rows,design=digest(HERE/"fixed_interventions.json"),code=[
        digest(p) for p in (Path(__file__),HERE/"p4_cost_pilot.py",HERE/"strong_geometry.py",Path(p4.__file__),Path(stream.__file__))]))
    return dict(key=key,rows=rows,weights=weights,role=role)


def role_run(role,cells,record,account):
    model_path=p4.ROOT/"models"/(p4.PARENT if role=="parent" else p4.CHILD)
    directory=OUT/role
    directory.mkdir(exist_ok=True)
    save_once(directory/"identity.json",record)
    rows=record["rows"]
    key=record["key"]
    model=stream.make_stream(model_path)
    shift=0 if role=="parent" else 16
    native_step=model.step_full
    def counted_step(hidden):
        account.spend(f"{role}/base/chunk{chunk}/L{model.cur}/len{hidden.shape[1]}")
        return native_step(hidden)
    model.step_full=counted_step
    for chunk in range(4):
        if (OUT/"STOP").exists():raise ValueError("Global STOP")
        chunk_rows=rows[chunk*16:(chunk+1)*16];folder=directory/f"chunk_{chunk}"
        cfg=p4.Cfg(folder,{role:model_path},None,[],roles=(role,));p4.guard(cfg)
        b,_=p4.get_base(cfg,model,role,"sentiment_direct",chunk_rows,[l+shift for l in DEPTHS])
        margins=b["margin_base"].numpy()
        if not np.isfinite(margins).all():raise ValueError("Nonfinite baseline")
        bp=cfg.cache/f'{model_path.name}_{p4.SPLIT[role]}_sentiment_direct.pt'; bs=digest(bp)
        save_once(folder/"baseline.json",dict(key=key,base_digest=bs,blocks=[r["block"] for r in chunk_rows],margins=margins.tolist()))
        for i,cell in enumerate(cells):
            sd=folder/cell["source"];sk=key+"|"+str(chunk)+"|"+cell["source"]+"|"+bs
            result=run_source(model,b,chunk_rows,role,cell,sd,sk,cfg,account,chunk)
            summary=dict(key=sk,source=cell["source"],blocks=result["blocks"],margins=result["margins"].tolist(),
                         checks=result["checks"],terminal_layer_digest=result["terminal_layer_digest"])
            save_once(sd/"result.json",summary)
            print(f"{role} chunk {chunk+1}/4, source {i+1}/12, {100*(chunk*12+i+1)/48:.1f}%",flush=True)
    check_role_complete(directory,cells)


def main():
    if not any(frame.frame.f_globals.get("__spec__") and getattr(frame.frame.f_globals["__spec__"],"name",None)=="research_checks._worker"
               for frame in inspect.stack()):
        raise RuntimeError("Canonical research_checks launch required")
    import msvcrt
    OUT.mkdir(exist_ok=True)
    with (OUT/"worker.lock").open("a+b") as lock,torch.inference_mode():
        lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        p4.lowprio();p4.install_nommap()
        import shutil
        estimated=load(HERE/"cost_fit_eight/summary.json")["projected_bytes"]
        already=sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file())
        if shutil.disk_usage(OUT).free<4*2**30+max(0,estimated-already):raise ValueError("Insufficient prospective disk")
        account=Accounting(load(HERE/"admission_v1/schedule.json"),OUT/"forward_calls.jsonl")
        verify_external_models(load(HERE/"admission_v1/external_models.json"),p4.ROOT/"models")
        cells=load(HERE/"fixed_interventions.json")["cells"]
        if len(cells)!=12 or len({c["source"] for c in cells})!=12:raise ValueError("Need 12 frozen sources")
        panels={r:panel(r) for r in ("parent","child")}
        if {x["block"] for x in panels["parent"]}&{x["block"] for x in panels["child"]}:raise ValueError("Panel overlap")
        for role in ("parent","child"):
            path=OUT/(role+"_seal.json");directory=OUT/role
            expected=identity(role,panels[role])
            if not path.exists():role_run(role,cells,expected,account)
            if load(directory/"identity.json")!=expected:raise ValueError("Sealed input identity differs")
            check_role_complete(directory,cells)
            save_once(path,seal(directory))
        if not account.base.issubset(account.seen):raise ValueError("Incomplete forward accounting")
        from p4_panel_analysis import analyze
        for role in ("parent","child"):
            if load(OUT/(role+"_seal.json"))!=seal(OUT/role):raise ValueError("Pre-analysis seal differs")
        save_once(OUT/"result.json",analyze(OUT,cells))


if __name__=="__main__":main()

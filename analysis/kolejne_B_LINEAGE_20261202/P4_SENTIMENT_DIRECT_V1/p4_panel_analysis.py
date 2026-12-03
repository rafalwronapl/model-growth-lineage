"""Preregistered identification and restoration analyses, also usable on synthetic arrays."""
import itertools
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from p4_replikacja_rank import summarize

def load(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def update_geometry(audit,target,ghosts,q):
    target=np.asarray(target,dtype=np.float64)
    ghosts=np.asarray(ghosts,dtype=np.float64)
    q=np.asarray(q,dtype=np.float64)
    if ghosts.shape!=(5,len(target)) or q.shape!=target.shape:raise ValueError("Geometry audit layout")
    r=np.linalg.norm(target)
    norm_err=np.abs(np.linalg.norm(ghosts,axis=1)-r)
    direct_err=np.abs((ghosts-target)@q)
    if (not np.isfinite(norm_err).all() or not np.isfinite(direct_err).all()
        or np.any(norm_err>1e-7+1e-5*r) or np.any(direct_err>1e-7+1e-5*np.linalg.norm(q)*r)
        or (r==0 and np.any(ghosts!=0))):raise ValueError("Recomputed geometry failed")
    audit[0]+=5
    audit[1]=max(audit[1],float(norm_err.max()))
    audit[2]=max(audit[2],float(direct_err.max()))


def source_data(root,role,cell):
    audit={k:[0,0.,0.] for k in ("source","target_applied","target_column_sum")}
    profile_sums=[]; real_blocks=[]; direct=[]; margins=[]; blocks=[]
    shift=0 if role=="parent" else 16
    layers=list(range(cell["parent_layer"]+1,32))
    for chunk in range(4):
        folder=root/role/f"chunk_{chunk}"/cell["source"]
        result=load(folder/"result.json")
        blocks.extend(result["blocks"]);margins.extend(result["margins"])
        with np.load(folder/"source.npz",allow_pickle=False) as rec:
            if rec["blocks"].tolist()!=result["blocks"]:raise ValueError("Block mismatch")
            q=rec["q"].astype(float);delta=rec["delta"].astype(float);ghosts=rec["ghosts"].astype(float)
            for i in range(8):update_geometry(audit["source"],delta[i],ghosts[:,i],q[i])
            direct.append(np.column_stack(((q*delta).sum(1),(q[None]*ghosts).sum(2).T)))
        chunk_sum=[];chunk_blocks=[]
        for l in layers:
            with np.load(folder/f"L{l+shift}.npz",allow_pickle=False) as rec:
                if role=="child" and any(t["child_layer"]==l+shift for t in cell["targets"]):
                    for i in range(8):
                        for label,name in (("target_applied","a2_write"),("target_column_sum","column_sum")):
                            update_geometry(audit[label],rec[f"b{i}_{name}"],rec[f"b{i}_ghosts"],q[i])
                values=np.stack([rec[f"b{i}_source_profile"] for i in range(8)])
            if values.ndim!=3 or values.shape[:2]!=(8,6) or not np.isfinite(values).all():raise ValueError("Bad profile")
            chunk_sum.append(values.sum(axis=0,dtype=np.float64))
            chunk_blocks.append(values[:,0,:])
        profile_sums.append(np.concatenate(chunk_sum,axis=1));real_blocks.append(np.concatenate(chunk_blocks,axis=1))
    if len(blocks)!=len(set(blocks)) or len(blocks)!=32:raise ValueError("Need 32 independent panel block identifiers")
    return dict(geometry=audit,blocks=blocks,sums=np.sum(profile_sums,axis=0),real=np.concatenate(real_blocks),
                direct=np.concatenate(direct),margins=np.asarray(margins))


def vector(d,arm,drop=None):
    v=d["sums"][arm]
    a=d["direct"][:,arm].sum()
    if drop is not None:
        if arm!=0:raise ValueError("Block sensitivity defined for the real profile")
        v=v-d["real"][drop]
        a-=d["direct"][drop,arm]
    norm=np.linalg.norm(v)
    if a==0 or norm==0 or not np.isfinite(a) or not np.isfinite(norm):return None
    return -np.sign(a)*v/norm


def matrix(parents,children,arm=0,drop_parent=None,drop_child=None):
    p=[vector(d,arm,drop_parent) for d in parents];c=[vector(d,arm,drop_child) for d in children]
    return np.asarray([[float(x@y) if x is not None and y is not None else -np.inf for y in c] for x in p])


def hits(m):
    valid=np.isfinite(m)
    top=valid & (m==m.max(axis=1,keepdims=True))
    return int(np.trace(top & (top.sum(axis=1)==1)[:,None]))


def restoration(margins,signs,blocks):
    x=np.asarray(margins,dtype=float);signs=np.asarray(signs,dtype=float)
    if x.shape!=(12,32,21) or signs.shape!=(12,) or not np.isfinite(x).all() or not np.isin(signs,[-1,0,1]).all():
        raise ValueError("Wrong arm grid")
    y=signs[:,None,None]*(x[:,:,1,None]-x)
    h=abs(x[:,:,1,None]-x[:,:,0,None])-abs(x-x[:,:,0,None])
    components=np.stack((y[:,:,2]-y[:,:,3:8].mean(-1),y[:,:,2]-y[:,:,8:13].mean(-1),h[:,:,2]),axis=-1)
    per_block=components.mean(axis=0)
    rng=np.random.default_rng(20261202)
    replicates=per_block[rng.integers(0,32,size=(5000,32))].mean(axis=1)
    left,right,negative_upper=np.quantile(replicates,[.025,.975,1-.05/3],axis=0)
    verdict=("WSPARTE (małe n)" if np.all(left>0) else
             "OBALONE" if np.any(negative_upper<0) else "NIEROZSTRZYGNIĘTE")
    return dict(components=["target_minus_A","target_minus_B","H_target"],mean=per_block.mean(0).tolist(),
                ci95=np.column_stack([left,right]).tolist(),upper_bonferroni=negative_upper.tolist(),verdict=verdict,
                H_positive_fraction=float((h[:,:,2]>0).mean()),
                mean_H_by_arm=h.mean(axis=(0,1)).tolist(),H_positive_fraction_by_arm=(h>0).mean(axis=(0,1)).tolist(),
                mean_Y_by_arm=y.mean(axis=(0,1)).tolist(),H_arms=h.tolist(),Y_arms=y.tolist(),margins=x.tolist(),
                per_source=components.mean(1).tolist(),per_source_block=components.tolist(),
                per_depth=components.reshape(3,4,32,3).mean(axis=(1,2)).tolist(),blocks=blocks)


def baseline_details(root,role):
    blocks=[];margins=[]
    for chunk in range(4):
        d=load(root/role/f"chunk_{chunk}"/"baseline.json");blocks.extend(d["blocks"]);margins.extend(d["margins"])
    if len(margins)!=64 or blocks[::2]!=blocks[1::2]:raise ValueError("Baseline layout")
    return dict(blocks=blocks,margin=margins,accuracy_pos=float(np.mean(np.array(margins[::2])>0)),
                accuracy_neg=float(np.mean(np.array(margins[1::2])>0)))


def analyze(root,cells):
    audits={}
    real={};nulls=[{} for _ in range(5)];dropped={"parent":[0]*32,"child":[0]*32};all_margins=[];block_order={}
    role_baselines={r:baseline_details(root,r) for r in ("parent","child")}
    for layer in (24,25,26):
        group=[c for c in cells if c["parent_layer"]==layer]
        if len(group)!=4:raise ValueError("Four addresses per depth required")
        p=[source_data(root,"parent",cell) for cell in group];c=[source_data(root,"child",cell) for cell in group]
        for role,ds in (("parent",p),("child",c)):
            audits.setdefault(role,{}).update({cell["source"]:row["geometry"] for cell,row in zip(group,ds)})
            block_order.setdefault(role,ds[0]["blocks"])
            if any(row["blocks"]!=block_order[role] for row in ds) or role_baselines[role]["blocks"][::2]!=block_order[role]:
                raise ValueError("Unpaired source block order")
        real[layer]=matrix(p,c)
        for k in range(5):nulls[k][layer]=matrix(p,c,k+1)
        for j in range(32):
            dropped["parent"][j]+=hits(matrix(p,c,drop_parent=j));dropped["child"][j]+=hits(matrix(p,c,drop_child=j))
        all_margins.extend(d["margins"] for d in c)
    observed=summarize(real); controls=[summarize(n) for n in nulls]
    excess=observed["correct"]-np.mean([n["correct"] for n in controls])
    signs=[cell["prediction_sign"] for layer in (24,25,26) for cell in cells if cell["parent_layer"]==layer]
    return dict(source_order=[c["source"] for layer in (24,25,26) for c in cells if c["parent_layer"]==layer],
                geometry_audit=dict(fields=["count","max_abs_norm_error","max_abs_direct_error"],by_role_source=audits),
                baseline=role_baselines,identification=observed,identification_pass=bool(observed["p_one_sided"]<.05),
                five_geometry_controls=controls,real_minus_mean_control_hits=float(excess),
                direction_specificity_diagnostic_pass=bool(excess>0),leave_one_block_out_top1=dropped,blocks=block_order,
                restoration=restoration(all_margins,signs,block_order["child"]))

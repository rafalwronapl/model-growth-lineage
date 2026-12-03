"""Materialize all fixed parent-chosen addresses and their child homologues, without outcomes."""
import json
from pathlib import Path
import math
import os
from strong_fit_remaining import HERE,FIRST,schedule,coordinates,read,check_frozen,digest

DEST=HERE/"fixed_interventions.json"


def entry(result):
    source=result["source"];sl,sn=coordinates(source)
    chosen=result["top5"]; matched=result["matches"]
    if len(chosen)!=5 or len(matched)!=5 or result["status"]!="MATCHED_FIT": raise ValueError(f"{source}: incomplete selection")
    lookup={(m["layer"],m["target"]):m for m in matched}
    if set(lookup)!={(l,n) for l,n,_ in chosen}: raise ValueError(f"{source}: target disagreement")
    sign=int(math.copysign(1,sum(v for _,_,v in chosen))) if sum(v for _,_,v in chosen)!=0 else 0
    if sign!=result["prediction_sign"]:raise ValueError(f"{source}: sign differs")
    controls=[[] for _ in range(5)]; target=[]; ratios=[]
    for l,n,v in chosen:
        if not sl<l<=31 or not math.isfinite(v):raise ValueError(f"{source}: target outside reachable mapped range")
        m=lookup[l,n]; target.append(dict(parent_layer=l,child_layer=l+16,neuron=n,predicted_write=v))
        if len(m["donors"])!=5:raise ValueError(f"{source}: need five donor replicates")
        for arm,a in enumerate(m["donors"]):
            if m["raw"][3]<=0:raise ValueError(f"{source}: undefined raw scale diagnostic")
            ratios.append(a["raw"][3]/m["raw"][3])
            controls[arm].append(dict(parent_layer=l,child_layer=l+16,neuron=a["neuron"]))
    donors={(r["parent_layer"],r["neuron"]) for arm in controls for r in arm}
    if len(donors)!=25 or donors.intersection(lookup):raise ValueError(f"{source}: overlapping donors")
    return dict(source=source,parent_layer=sl,child_layer=sl+16,neuron=sn,prediction_sign=sign,
                targets=target,control_arms=controls,raw_donor_to_target_direct_ratio=ratios)


def main():
    names=schedule();check_frozen(names)
    summary=read(HERE/"strong_fit_remaining/summary.json")
    if summary["all_12_matched"] is not True or set(summary["results"])!=set(names):raise ValueError("Incomplete source coverage")
    mapping=read(HERE.parents[1]/"families_20261118/dus_map_Yi.json")
    mapped={r["child"]:r["best_parent"] for r in mapping["layers"]}
    if any(mapped.get(l+16)!=l for l in range(24,32)): raise ValueError("Selected downstream homology map mismatch")
    cells=[]
    for name in [FIRST,*names]:
        path=(HERE/"strong_fit_first/result.json" if name==FIRST else HERE/"strong_fit_remaining"/name/"result.json")
        raw=read(path)
        if raw["source"]!=name or (name!=FIRST and raw["key"]!=summary["key"]+"|"+name):raise ValueError("Incorrect FIT provenance")
        if name==FIRST and digest(path)!=summary["first_result_digest"]:raise ValueError("First source changed")
        cells.append(entry(raw)|{"origin":str(path.relative_to(HERE)).replace(chr(92),"/")})
    output=dict(scope="fixed parent FIT predictions for 12 sources; no prospective outcomes",
                task="sentiment",cls="neg",parents="Yi-6B",child="Yi-9B",cells=cells)
    serialized=json.dumps(output,indent=2,ensure_ascii=False)+"\n"
    if DEST.exists() and DEST.read_text(encoding="utf-8")!=serialized:raise ValueError("Existing fixed package differs")
    if not DEST.exists():
        tmp=DEST.with_suffix(".tmp"); tmp.write_text(serialized,encoding="utf-8");os.replace(tmp,DEST)
    print("12 sources, 60 target slots, 300 fixed donor slots; parent and child coordinates recorded")


if __name__=="__main__":main()

"""FIT-only cost model: 4 x 8 blocks/role, 4 frozen sources at each of 3 depths."""
import math


def estimate(role_results):
    if set(role_results)!={"parent","child"}:raise ValueError("Both FIT roles required")
    hours={}
    for role,results in role_results.items():
        seconds=results["source_seconds"]
        if set(seconds)!={"24","25","26"}:raise ValueError("Missing depth")
        if not all(math.isfinite(x) and x>0 for x in [results["base_seconds"],*seconds.values()]):raise ValueError("Invalid cost")
        role_total=4*(results["base_seconds"]+4*sum(seconds.values()))
        hours[role]=role_total/3600
    return hours


def batch_indices(rows):
    if len(rows)!=20 or len(set(r["block"] for r in rows))!=10: raise ValueError("Ten paired FIT blocks required")
    for a,b in zip(rows[::2],rows[1::2]):
        if a["block"]!=b["block"] or [a["cls"],b["cls"]]!=["pos","neg"]:raise ValueError("Invalid FIT construction")
    # Include bookmobile (for calibrated numeric parity) and the longest available inputs.
    blocks=[rows[0]["block"]]
    blocks+=sorted([r["block"] for r in rows[2::2]],key=lambda s:(-max(len(r["ids"]) for r in rows if r["block"]==s),s))[:7]
    return [i for i,r in enumerate(rows) if r["block"] in blocks]

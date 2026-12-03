"""Balanced SEL-only baseline and timed technical arms on the released KL3M endpoints."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import statistics
import sys
import time
from threading import Event, Thread

import psutil
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from p10_fit_kl3m import HERE, PROMPTS, measure

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/lineage_v5_20261121"))
import e3_tasks

OUT = HERE / "P10_KL3M_BALANCED_FIT"
TASKS = ("num_close", "yesno", "sva_was", "pronoun_distract")
ENDS = ("step0", "step15500")
BUDGET = 1800
MIN_FREE = 2 * 1024**3


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def paths():
    receipt = json.loads((HERE / "P10_KL3M_WEIGHT_CHECK.json").read_bytes())
    return dict(zip(ENDS, [Path(p).parent for p in receipt["verified_weight_files"][1:]], strict=True))


def encode(tok, row):
    opts = {"add_special_tokens": bool(tok.add_bos_token)}
    ids = tok.encode(row["text"], **opts)
    targets = [tok.encode(row["text"] + row[key], **opts) for key in ("pos", "neg")]
    if any(v[:-1] != ids for v in targets) or targets[0][-1] == targets[1][-1]:
        raise ValueError(f"Unusable tokenization {row}")
    return ids, [v[-1] for v in targets]


def panel():
    tokenizers = [AutoTokenizer.from_pretrained(p, local_files_only=True) for p in paths().values()]
    groups = {t: defaultdict(dict) for t in TASKS}
    for r in e3_tasks.generate_all():
        if r["task"] in groups and e3_tasks.LC.block_set(r["block"]) == "SEL":
            groups[r["task"]][r["block"]].setdefault(r["cls"], r)
    rows, coverage = [], {}
    for task, blocks in groups.items():
        labels = sorted({c for dd in blocks.values() for c in dd})
        if len(labels) != 2:
            raise ValueError(task)
        order = sorted(blocks, key=lambda b: e3_tasks.LC._order(task, b))
        pairs = [b for b in order if len(blocks[b]) == 2]
        if pairs:
            selected = [blocks[b][c] for b in pairs for c in labels]
        else:
            lists = [[blocks[b][c] for b in order if c in blocks[b]] for c in labels]
            selected = [r for pair in zip(*lists) for r in pair]
        if not selected:
            raise ValueError(f"No balanced panel for {task}")
        coverage[task] = dict(classes=labels, native_paired_blocks=len(pairs), n=len(selected),
                              design="within_block" if pairs else "descriptive_across_blocks")
        for idx,r in enumerate(selected):
            ids = encode(tokenizers[0],r)
            if ids != encode(tokenizers[1],r):
                raise ValueError("Endpoint tokenization differs")
            rows.append(dict(r, ids=ids[0], targets=ids[1], split="SEL", timed_arms=idx==0,
                             reused_technical=r["text"] in PROMPTS))
    return dict(rows=rows, coverage=coverage, wall_budget_seconds=BUDGET, min_free_bytes=MIN_FREE)


def collect(stage):
    paths_by_end = paths()
    data = json.loads((OUT/"panel.json").read_bytes())
    units = OUT/stage
    previous_wall = 0.0
    if (units/"original_loading.json").is_file() and (units/"row149.json").is_file():
        original = units/"original_loading.json"
        previous_wall = json.loads(original.read_bytes())["seconds"] + max(
            0.0, (units/"row149.json").stat().st_mtime - original.stat().st_mtime)
    if psutil.virtual_memory().available < MIN_FREE: raise SystemExit("Insufficient free RAM before load")
    started = time.monotonic()
    proc = psutil.Process()
    proc.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    torch.set_num_threads(3)
    print("loading", stage, flush=True)
    model = AutoModelForCausalLM.from_pretrained(paths_by_end[stage], local_files_only=True,
        dtype=torch.float32, attn_implementation="eager").eval()
    load_seconds = time.monotonic()-started
    units = OUT/stage
    units.mkdir(exist_ok=True)
    save(units/"loading.json", dict(seconds=load_seconds,dtype=str(model.dtype),pid=os.getpid()))
    for i,r in enumerate(data["rows"]):
        dest=units/f"row{i:03}.json"
        if dest.exists():
            saved=json.loads(dest.read_bytes())
            if saved["row"]!=r or saved["stage"]!=stage: raise ValueError("Mismatched cache")
            continue
        if previous_wall+time.monotonic()-started > BUDGET/2 or psutil.virtual_memory().available < MIN_FREE:
            raise SystemExit("Resource gate reached")
        samples=[proc.memory_info().rss]
        stop=Event()
        def sample():
            while not stop.wait(.05): samples.append(proc.memory_info().rss)
        sampler=Thread(target=sample,daemon=True);sampler.start()
        t=time.monotonic()
        try:
            if r["timed_arms"]:
                margins,acts=measure(model,(r["ids"],r["targets"]))
                margin=margins[0]
                aux=dict(margins=margins, activations=acts)
            else:
                with torch.inference_mode():
                    logits=model(input_ids=torch.tensor([r["ids"]]),use_cache=False,logits_to_keep=1).logits[0,-1]
                margin=float(logits[r["targets"][0]]-logits[r["targets"][1]])
                aux={}
        finally:
            stop.set(); sampler.join()
        seconds=time.monotonic()-t
        if not math.isfinite(margin): raise ValueError("Nonfinite margin")
        save(dest,dict(stage=stage,row=r,margin=margin,seconds=seconds,
                       peak_sampled_rss=max(*samples,proc.memory_info().rss),**aux))
        print(stage,i+1,"/",len(data["rows"]),r["task"],round(seconds,2),flush=True)


def summarize():
    p=json.loads((OUT/"panel.json").read_bytes()); result={}
    for end in ENDS:
        entries=[json.loads((OUT/end/f"row{i:03}.json").read_bytes()) for i in range(len(p["rows"]))]
        result[end]={}
        for task in TASKS:
            rr=[v for v in entries if v["row"]["task"]==task]
            margins=[v["margin"] for v in rr]
            acc={c:statistics.mean(v["margin"]>0 for v in rr if v["row"]["cls"]==c) for c in p["coverage"][task]["classes"]}
            result[end][task]=dict(n=len(rr), accuracy=statistics.mean(v>0 for v in margins),
                by_class=acc, ties=margins.count(0), quartiles=statistics.quantiles(margins,n=4,method="inclusive"),
                representative_seconds=next(v["seconds"] for v in rr if v["row"]["timed_arms"]),
                run_seconds=sum(v["seconds"] for v in rr),max_sampled_rss=max(v["peak_sampled_rss"] for v in rr))
    save(OUT/"result.json",dict(coverage=p["coverage"],results=result))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=("prepare",*ENDS,"summary"))
    args=ap.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.stage=="prepare":
        spec=panel()
        dest=OUT/"panel.json"
        if dest.exists() and json.loads(dest.read_bytes())!=spec: raise ValueError("Changed panel")
        if not dest.exists(): save(dest,spec)
        print(spec["coverage"],flush=True)
    elif args.stage=="summary": summarize()
    else: collect(args.stage)


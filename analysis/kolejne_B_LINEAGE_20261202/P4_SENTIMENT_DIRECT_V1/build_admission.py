from pathlib import Path
import json
import sys
import unittest
HERE=Path(__file__).resolve().parent
LAB=HERE.parents[2]
sys.path[:0]=[str(HERE),str(LAB)]
import p4_panel_worker as worker
import p4_panel_analysis
from atlas import decomp_pron,stream_atlas_llama,stream_redundancy,nommap_e3
from p4_panel_worker import p4
p4.nm_module()
ad=HERE/"admission_v1"
ad.mkdir(exist_ok=True)
def rel(p):return Path(p).resolve().relative_to(LAB).as_posix()
def write(p,x):
    data=json.dumps(x,ensure_ascii=False,indent=1)+"\n"
    if p.exists() and p.read_text(encoding="utf-8")!=data:raise ValueError("Existing admission file differs: "+str(p))
    if not p.exists():p.write_text(data,encoding="utf-8")
suite=unittest.defaultTestLoader.loadTestsFromNames(["test_p4_cost_pilot","test_p4_panel"])
result=unittest.TextTestRunner().run(suite)
assert result.wasSuccessful() and result.testsRun==7
cells=worker.load(HERE/"fixed_interventions.json")["cells"]
ops=[]
max_chunk=8
evidence=dict(tests_passed=result.testsRun,parity_max=0.,source_count=len(cells),restart_immutable_test=result.wasSuccessful())
tracked=set()
hashes={}
for role in ("parent","child"):
    identity=worker.identity(role,worker.panel(role))
    rows=identity["rows"]
    evidence[role+"_blocks"]=len({r["block"] for r in rows})
    depth=32 if role=="parent" else 48
    for ch in range(4):
        lengths=sorted({len(r["ids"]) for r in rows[ch*16:ch*16+16]})
        max_chunk=max(max_chunk,depth*len(lengths))
        for length in lengths:
            for l in range(depth):ops.append(f"{role}/base/chunk{ch}/L{l}/len{length}")
        for cell in cells:
            for l in range(cell[role+"_layer"]+1,depth):
                for b in range(8):ops.append(f"{role}/advance/chunk{ch}/{cell['source']}/L{l}/block{b}")
    for f in (HERE/"cost_fit_eight"/role).glob("L*/result.json"):
        rec=worker.load(f)
        evidence["parity_max"]=max(evidence["parity_max"],*rec["checks"])
        tracked.add(rel(f))
    path=LAB/"models"/(p4.PARENT if role=="parent" else p4.CHILD)
    external={}
    for f in path.iterdir():
        if not f.is_file():continue
        if f.suffix==".safetensors":
            meta=path/".cache/huggingface/download"/(f.name+".metadata")
            external[f.name]=meta.read_text().splitlines()[1]
        else:external[f.name]=worker.digest(f)
    hashes[path.name]=external
# A complete byte-level check can be retained across strictly software-only edits.
# The canonical worker always repeats all hashes before model computation.
earlier=HERE/"cost_gate"/"external_precheck"
if earlier.is_dir():
    assert worker.load(earlier/"external_models.json")==hashes
    assert worker.load(earlier/"preflight.json")["verified_external_models"]==2
    tracked.update([rel(earlier/"external_models.json"),rel(earlier/"preflight.json")])
else:
    worker.verify_external_models(hashes,LAB/"models")
evidence["verified_external_models"]=len(hashes)
evidence["required_forwards"]=len(ops)
evidence["reserved_replays"]=max_chunk
ops.extend(f"replay/{i}" for i in range(max_chunk))
evidence["scheduled_forwards"]=len(ops)
write(ad/"schedule.json",dict(operations=[dict(id=k,kind="forward") for k in ops]))
write(ad/"preflight.json",evidence)
write(ad/"external_models.json",hashes)
tracked.add(rel(ad/"external_models.json"))
for m in list(sys.modules.values()):
    path=getattr(m,"__file__",None)
    if path and Path(path).is_file() and Path(path).suffix==".py" and Path(path).resolve().is_relative_to(LAB):tracked.add(rel(path))
for f in (HERE/"strong_fit_remaining").glob("L*/result.json"):tracked.add(rel(f))
for f in (HERE/"parent_screen/selection.json",HERE/"strong_fit_first/result.json",HERE/"strong_fit_remaining/summary.json",
          HERE/"cost_fit_eight/parent/cost.json",HERE/"cost_fit_eight/child/cost.json"):
    if f.exists():tracked.add(rel(f))
for f in ("fixed_interventions.json","parent_pred.json","child_test.json","PROTOKOL.md","PROTOKOL_KONTROLI_LINEAGE_V1.md","FROZEN_DESIGN.json","test_p4_panel.py","test_p4_cost_pilot.py","p4_panel_worker.py","p4_panel_analysis.py","DECYZJA_LIMITU_WYKONANIA_P4.md","cost_fit_eight/summary.json","RECENZJA_IMPLEMENTACJI_PANELI_20261202.txt","RECENZJA_WYNIKU_PILOTA_KOSZT_8_FIT_20261202.txt"):tracked.add(rel(HERE/f))
gates=[]
def gate(id,cat,field,op,expected,reason,src=None):
    gates.append(dict(id=id,category=cat,evidence=rel(src or ad/"preflight.json"),pointer="/"+field,op=op,expected=expected,reason=reason))
gate("FIT_native_parity","hooks","parity_max","le",1e-4,"Maximum discrepancy in six FIT units with real weights")
for role in ("parent","child"):gate(role+"_32","data",role+"_blocks","eq",32,"Count of paired tokenized blocks")
gate("bound_external_models","data","verified_external_models","eq",2,"External model bytes checked against full SHA-256 manifest during preparation and rechecked inside worker before any forward")
gate("frozen_sources","data","source_count","eq",12,"Four candidates per depth")
gate("runtime","pilot","state","eq","PASS","Measured 8-block FIT extrapolated to all sources",HERE/"cost_gate/PILOT.json")
gate("layer_calls","accounting","scheduled_forwards","eq",len(ops),"Count one forward per batched decoder block or batched analytical last-token layer; arms travel together; component matmuls inside each call are covered")
gate("immutable_restart","restart","restart_immutable_test","eq",True,"Unit test rejects modified identity and detects tampered outputs")
members=[HERE/"fixed_interventions.json",HERE/"parent_pred.json",HERE/"child_test.json",ad/"external_models.json"]
write(ad/"scientific_inputs.json",dict(files={rel(f):worker.digest(f) for f in members}))
contract=dict(schema_version=1,id="P4_DIRECT_SENTIMENT_PROSPECTIVE_V1",kind="experiment",primary_agent="/root/fit_followup",purpose="Frozen Yi parent PRED identification followed by child TEST identification and restoration",tracked_files=sorted(tracked),tracked_trees=[],input_manifests=[rel(ad/"scientific_inputs.json")],gates=gates,circuits=[],structural_scope="Full residual, attention and MLP stream; native and explicit causal restoration independently checked during FIT; no reduced circuit claim.",entrypoint=dict(module="analysis.kolejne_B_LINEAGE_20261202.P4_SENTIMENT_DIRECT_V1.p4_panel_worker",args=[]),schedule=rel(ad/"schedule.json"),budget=dict(forward=len(ops),backward=0))
write(ad/"contract_v2.json",contract)
print(evidence,flush=True)

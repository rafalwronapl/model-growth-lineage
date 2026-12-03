import json
from pathlib import Path
import re
here=Path(__file__).resolve().parent
history=json.loads((here.parent/"P4_mediatory_yi/units_P4.json").read_text(encoding="utf-8"))
used={r["cell_id"].split("|")[-1] for r in history["cells"]}
atlas=json.loads((here.parents[1]/"lineage_v5_20261121/e3b/parent_records.json").read_text(encoding="utf-8"))["SEL"]["sentiment"]
candidates={}
for layer in (24,25,26):
    rows=[]
    for addr in sorted(atlas, key=lambda a:tuple(map(int,re.fullmatch(r"L(\d+)N(\d+)",a).groups()))):
        if not addr.startswith(f"L{layer}N"):
            continue
        reason="historical P4 source" if addr in used else "changed-readout pilot source" if addr=="L24N96" else None
        rows.append(dict(address=addr,excluded_because=reason))
    assert sum(x["excluded_because"] is None for x in rows)>=4
    candidates[layer]=rows
out=dict(status="candidate inventory before parent FIT, no ranking", source="e3b/parent_records.json > SEL > sentiment (address keys only)", layers=candidates)
(here/"source_inventory.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
for l,rows in candidates.items():
    print(l, len(rows),sum(x["excluded_because"] is None for x in rows))

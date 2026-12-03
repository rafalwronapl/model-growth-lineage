"""Build and validate prospective input texts. No model weights or outcomes are read."""
import json
from pathlib import Path
import random
import sys
import unicodedata

here = Path(__file__).resolve().parent
lab = here.parents[2]
sys.path[:0] = [str(lab), str(lab / "analysis/lineage_v5_20261121")]
import e3_tasks
from transformers import AutoTokenizer

names = """planetarium;observatory;recycling center;maritime museum;puppet theater;sailing school;roller rink;ice palace;paintball park;climbing wall;archery range;trampoline park;ski lodge;riding school;music hall;opera house;dance academy;ballet school;ceramics workshop;weaving mill;glassworks;print studio;paper mill;carriage house;watch workshop;costume warehouse;photography school;broadcast studio;recording booth;chocolate workshop;honey farm;olive press;apple orchard;tea plantation;vineyard;spice market;bread school;coffee roastery;cheese cellar;jam kitchen;seabird sanctuary;butterfly house;turtle hatchery;raptor center;otter reserve;wildflower meadow;pine forest;wetland reserve;marsh lookout;cliff refuge;canyon campsite;desert garden;bamboo grove;fern nursery;rock pool;coral exhibit;lighthouse;windmill;water tower;railway roundhouse;signal box;canal lock;weather station;timber yard""".split(";")
def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().replace("-", " ").split())

draft = json.loads((here.parent / "P4_prompty_propozycja.json").read_text())
fit = json.loads((here.parent / "P4_FIT_REVISED_READOUT/pilot.json").read_text())["parent"]["blocks"]
excluded = set(map(norm, fit))
excluded.update(norm(r["block"]) for r in e3_tasks.generate_all() if r["task"] == "sentiment")
excluded.update(norm(r["block"]) for role in ("parent_pred","child_test") for r in draft[role])
assert len(names) == len(set(map(norm,names))) == 64
assert not set(map(norm,names)) & excluded, sorted(set(map(norm,names)) & excluded)
random.Random(20261202).shuffle(names)
tokens = [AutoTokenizer.from_pretrained(lab/"models"/model,local_files_only=True) for model in ("Yi-6B","Yi-9B")]
labels = {"pos": ("excellent and enjoyable", " positive"," negative"), "neg": ("awful and deeply disappointing"," negative"," positive")}
def one(tok, word):
    ids=tok.encode(word,add_special_tokens=False)
    assert len(ids)==1, (word,ids)
    return ids[0]

panels = {}
for role,blocks in (("parent_pred",names[:32]),("child_test",names[32:])):
    rows = []
    for block in blocks:
        for cls,(description,correct,wrong) in labels.items():
            text=f"The visit to the {block} was {description}. The overall sentiment was"
            ids=[t.encode(text,add_special_tokens=False) for t in tokens]
            assert ids[0]==ids[1] and len(ids[0])>0
            outputs=[[one(t,word) for word in (correct,wrong)] for t in tokens]
            assert outputs[0]==outputs[1] and outputs[0][0]!=outputs[0][1]
            rows.append(dict(block=block,cls=cls,text=text,correct=correct,wrong=wrong,pos_id=outputs[0][0],neg_id=outputs[0][1]))
    panels[role]=rows
assert len(set(x["text"] for rows in panels.values() for x in rows))==128
for role,rows in panels.items():
    (here/f"{role}.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")
print("64 unique blocks, 32 per role, 128 unique prompts; exclusion and tokenizer checks passed")

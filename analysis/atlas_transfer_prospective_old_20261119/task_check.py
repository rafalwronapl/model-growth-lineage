"""Sam tokenizer (CPU): dla kandydatów na nowe zadania sprawdza, ile wierszy/bloków FIT/TEST zostaje po filtrze jednotokenowym
pos/neg w obu parach (tokenizery Qwen2.5 i Qwen3) i jakie są klasy. Wynik: task_check.json."""
import json,os,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from transformers import AutoTokenizer
from atlas.tasks import build
CAND=['sva_that','sva_probably','sva_simple','pronoun_his','pronoun_said','truefalse','animal_sound','addition','greater_than',
      'days','months','numbers','letters','ioi','copy_seq']
class Sh:
    def __init__(s,p):s.tok=AutoTokenizer.from_pretrained(p)
    def token_id(s,w):
        i=s.tok(w,add_special_tokens=False)['input_ids'];return i[0] if len(i)==1 else None
    def ids(s,texts):return [s.tok(t,add_special_tokens=False)['input_ids'] for t in texts]
out={}
for m in ('Qwen2.5-14B','Qwen3-14B'):
    sh=Sh(str(ROOT/'models'/m));rr=build(sh,max_per_task=96,tasks=CAND,version=3);o={}
    for t in CAND:
        x=[r for r in rr if r['task']==t]
        o[t]=dict(n_fit=sum(r['split']=='FIT' for r in x),n_test=sum(r['split']=='TEST' for r in x),
                  fit_blocks=len({r['block'] for r in x if r['split']=='FIT'}),test_blocks=len({r['block'] for r in x if r['split']=='TEST'}),
                  classes=sorted({r['cls'] for r in x})[:12],n_classes=len({r['cls'] for r in x}),
                  test_class_counts={c:sum(r['cls']==c and r['split']=='TEST' for r in x) for c in sorted({r['cls'] for r in x})[:12]})
    out[m]=o
Path(__file__).with_name('task_check.json').write_text(json.dumps(out,indent=1),encoding='utf-8')
for t in CAND:print(t,{m:(out[m][t]['n_fit'],out[m][t]['n_test'],out[m][t]['test_blocks'],out[m][t]['n_classes']) for m in out})
